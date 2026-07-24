import json
import os
import random
import re
import shutil
import sqlite3
import tempfile
import time
from typing import Any, Callable, Iterable, List

from pydantic import BaseModel, ConfigDict, Field, ValidationError

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class EGSRequisiteRecord(BaseModel):
    requisite_code: str = Field(min_length=1)
    field_name: str = Field(min_length=1)
    dictionary_number: str = ""
    dictionary_mapping_detail: str = ""
    allowed_values_or_dict: str = ""
    page_number: str = ""

    model_config = ConfigDict(extra="forbid")


class GVPMappingRecord(BaseModel):
    requisite_code_egs: str = Field(min_length=1)
    requisite_code_gvp: str = Field(min_length=1)
    field_name_gvp: str = Field(min_length=1)
    mapped_values_gvp: dict[str, str] = Field(default_factory=dict)
    derivation_logic: str = ""

    model_config = ConfigDict(extra="forbid")


class GeminiPDFExtractor:
    """
    Класс для работы с Gemini API: извлечение реквизитов ЕГС и сопоставление с ГВП.
    """

    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash-lite"):
        if not GENAI_AVAILABLE:
            raise ImportError("Не установлена библиотека google-genai.")
        self.api_key = api_key
        self.model_name = model_name
        self.client = genai.Client(api_key=self.api_key)
        self.session_db_path = os.path.join(os.getcwd(), "session.db")
        self._init_checkpoint_store()
        self.max_retries = 3

    def _init_checkpoint_store(self) -> None:
        with sqlite3.connect(self.session_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
                   step TEXT NOT NULL,
                   key TEXT NOT NULL,
                   payload TEXT NOT NULL,
                   PRIMARY KEY (step, key)
                )
                """
            )

    def _load_checkpoint(self, step: str, key: str) -> dict[str, Any]:
        with sqlite3.connect(self.session_db_path) as conn:
            row = conn.execute(
                "SELECT payload FROM pipeline_checkpoints WHERE step = ? AND key = ?",
                (step, key),
            ).fetchone()
        if row is None:
            return {}
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return {}

    def _save_checkpoint(self, step: str, key: str, payload: dict[str, Any]) -> None:
        with sqlite3.connect(self.session_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pipeline_checkpoints(step, key, payload) VALUES (?, ?, ?)",
                (step, key, json.dumps(payload, ensure_ascii=False, sort_keys=True)),
            )
            conn.commit()

    def _upload_pdf_safe(self, pdf_path: str):
        temp_dir = tempfile.gettempdir()
        temp_ascii_pdf = os.path.join(temp_dir, f"temp_gemini_{int(time.time())}.pdf")
        try:
            shutil.copy2(pdf_path, temp_ascii_pdf)
            target = temp_ascii_pdf
        except Exception:
            target = pdf_path

        print(f"[+] Загрузка PDF: {target}")
        uploaded_file = self.client.files.upload(file=target)
        return uploaded_file, temp_ascii_pdf

    def _is_rate_limited(self, err: Exception) -> bool:
        message = str(err).lower()
        return "429" in message or "resource_exhausted" in message or "rate limit" in message

    def _wait_with_backoff(self, attempt: int, progress_callback: Callable | None = None, chunk_idx: int = 0, total_chunks: int = 1, message: str = "Повтор") -> None:
        base_delay = min(60, (2 ** attempt) + random.uniform(0.0, 1.5))
        if progress_callback:
            progress_callback(chunk_idx, total_chunks, f"{message}: пауза {base_delay:.1f}с")
        time.sleep(base_delay)

    def _parse_structured_json(self, raw_text: str, model_cls: type[BaseModel]) -> list[dict[str, Any]]:
        payload = json.loads(raw_text)
        if isinstance(payload, list):
            validated_rows = []
            for item in payload:
                validated_rows.append(model_cls.model_validate(item).model_dump())
            return validated_rows
        if isinstance(payload, dict):
            return [model_cls.model_validate(payload).model_dump()]
        raise ValueError("Gemini вернул неожиданный формат ответа")

    def _fallback_record(self, code: str, *, source: str = "Ошибка API") -> dict[str, Any]:
        return {
            "requisite_code": code,
            "field_name": "Не удалось извлечь (Ошибка API)",
            "allowed_values_or_dict": "—",
        }

    def _generate_chunk_with_retry(
        self,
        uploaded_file: Any,
        prompt: str,
        json_schema: dict[str, Any],
        progress_callback: Callable | None,
        chunk_idx: int,
        total_chunks: int,
        model_cls: type[BaseModel],
        *,
        use_temperature_zero: bool = False,
    ) -> list[dict[str, Any]]:
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                   model=self.model_name,
                   contents=[uploaded_file, prompt],
                   config=types.GenerateContentConfig(
                       response_mime_type="application/json",
                       response_schema=json_schema,
                       temperature=0.0 if use_temperature_zero or attempt > 0 else 0.1,
                   ),
                )
                if not response.text:
                   raise ValueError("Пустой ответ от Gemini")
                return self._parse_structured_json(response.text, model_cls)
            except (json.JSONDecodeError, ValidationError, ValueError) as err:
                last_error = err
                if self._is_rate_limited(err):
                   self._wait_with_backoff(attempt, progress_callback, chunk_idx, total_chunks, "Лимит API")
                   continue
                if attempt < self.max_retries - 1:
                   self._wait_with_backoff(attempt, progress_callback, chunk_idx, total_chunks, "Повтор JSON")
                   continue
                break
            except Exception as err:
                last_error = err
                if self._is_rate_limited(err):
                   self._wait_with_backoff(attempt, progress_callback, chunk_idx, total_chunks, "Лимит API")
                   continue
                if attempt < self.max_retries - 1:
                   self._wait_with_backoff(attempt, progress_callback, chunk_idx, total_chunks, "Повтор API")
                   continue
                break

        if last_error is not None:
            return []
        return []

    def enrich_requisites_with_gemini(self, pdf_path: str, requisite_codes: list, progress_callback=None, batch_size: int = 5) -> list:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF файл не найден: {pdf_path}")
        if not requisite_codes:
            return []

        unique_codes = list(dict.fromkeys(str(code) for code in requisite_codes))
        uploaded_file, temp_path = self._upload_pdf_safe(pdf_path)
        extracted_results: list[dict[str, Any]] = []

        try:
            chunks = [unique_codes[i:i + batch_size] for i in range(0, len(unique_codes), batch_size)]
            total_chunks = len(chunks)

            json_schema = {
                "type": "ARRAY",
                "items": {
                   "type": "OBJECT",
                   "properties": {
                       "requisite_code": {"type": "STRING"},
                       "field_name": {"type": "STRING"},
                       "dictionary_number": {"type": "STRING"},
                       "dictionary_mapping_detail": {"type": "STRING"},
                       "allowed_values_or_dict": {"type": "STRING"},
                       "page_number": {"type": "STRING"}
                   },
                   "required": ["requisite_code", "field_name", "dictionary_number", "dictionary_mapping_detail", "allowed_values_or_dict", "page_number"]
                }
            }

            for chunk_idx, chunk in enumerate(chunks, 1):
                chunk_str = ", ".join(chunk)
                if progress_callback:
                   progress_callback(chunk_idx, total_chunks, f"ЕГС Пакет {chunk_idx}/{total_chunks} [{chunk_str}]")

                checkpoint_payload = {}
                for code in chunk:
                   checkpoint_payload[code] = self._load_checkpoint("enrich", code)

                missing_codes = [code for code in chunk if not checkpoint_payload.get(code)]
                if not missing_codes:
                   continue

                prompt = f"""
                Проанализируй предоставленный PDF-документ (статкарты ЕГС).
                Найди информацию ДЛЯ КАЖДОГО реквизита: {', '.join(missing_codes)}.
                Обязательно найди наименование реквизита и допустимые значения (или ссылку на словарь, если значения в виде словаря).
                Если реквизит отсутствует в документе, укажи это в поле "field_name" как "Отсутствует".
                Сформируй массив JSON-объектов с деталями по каждому из реквизитов.
                """

                generated_items = self._generate_chunk_with_retry(
                   uploaded_file,
                   prompt,
                   json_schema,
                   progress_callback,
                   chunk_idx,
                   total_chunks,
                   EGSRequisiteRecord,
                   use_temperature_zero=True,
                )

                if not generated_items:
                   fallback_items = []
                   for code in missing_codes:
                       fallback_item = self._fallback_record(code)
                       fallback_items.append(fallback_item)
                       self._save_checkpoint("enrich", code, fallback_item)
                   extracted_results.extend(fallback_items)
                   continue

                for item in generated_items:
                   payload = dict(item)
                   if payload.get("requisite_code"):
                       self._save_checkpoint("enrich", str(payload["requisite_code"]), payload)
                       extracted_results.append(payload)

                for code in missing_codes:
                   if not any(str(item.get("requisite_code", "")) == code for item in generated_items):
                       fallback_item = self._fallback_record(code)
                       self._save_checkpoint("enrich", code, fallback_item)
                       extracted_results.append(fallback_item)

                time.sleep(1.0)
        finally:
            if uploaded_file:
                try:
                   self.client.files.delete(name=uploaded_file.name)
                except Exception:
                   pass
            if os.path.exists(temp_path):
                try:
                   os.remove(temp_path)
                except Exception:
                   pass

        return extracted_results

    def map_to_gvp_with_gemini(self, gvp_pdf_path: str, egs_records: list, progress_callback=None, batch_size: int = 3) -> list:
        """
        Второй этап: принимает список ЕГС-реквизитов и ищет их аналоги в справочниках ГВП.
        """
        if not os.path.exists(gvp_pdf_path):
            raise FileNotFoundError(f"PDF файл ГВП не найден: {gvp_pdf_path}")
        if not egs_records:
            return []

        uploaded_file, temp_path = self._upload_pdf_safe(gvp_pdf_path)
        gvp_results: list[dict[str, Any]] = []

        try:
            chunks = [egs_records[i:i + batch_size] for i in range(0, len(egs_records), batch_size)]
            total_chunks = len(chunks)

            json_schema = {
                "type": "ARRAY",
                "items": {
                   "type": "OBJECT",
                   "properties": {
                       "requisite_code_egs": {"type": "STRING", "description": "Оригинальный код ЕГС"},
                       "requisite_code_gvp": {"type": "STRING", "description": "Найденный код ГВП или 'Отсутствует'"},
                       "field_name_gvp": {"type": "STRING", "description": "Наименование в ГВП"},
                       "mapped_values_gvp": {"type": "OBJECT", "description": "Сопоставленные значения в формате {'значение_ЕГС': 'значение_ГВП'}. Несовпадающие отбрасываются."},
                       "derivation_logic": {"type": "STRING", "description": "Логика трансформации или указание на отсутствие аналога"}
                   },
                   "required": ["requisite_code_egs", "requisite_code_gvp", "field_name_gvp", "mapped_values_gvp", "derivation_logic"]
                }
            }

            for chunk_idx, chunk in enumerate(chunks, 1):
                chunk_json_str = json.dumps(chunk, ensure_ascii=False, sort_keys=True)
                if progress_callback:
                   progress_callback(chunk_idx, total_chunks, f"ГВП Пакет {chunk_idx}/{total_chunks}")

                prompt = f"""
                Тебе передан PDF со статкартами и справочниками Военной прокуратуры (ГВП).
                Ниже представлены реквизиты ЕГС (МВД/ГП РФ).
                Найди для них семантические аналоги в документе ГВП.

                Данные ЕГС для маппинга:
                {chunk_json_str}

                ПРАВИЛА:
                1. Ищи соответствие по смыслу наименования реквизита.
                2. Если аналог найден, запиши его новый код (requisite_code_gvp) и сопоставь значения (mapped_values_gvp).
                   Значения из ЕГС, которым нет аналога в ГВП, в результат не включаются.
                3. Если прямого реквизита нет, опиши в derivation_logic, как его вычислить из других, либо напиши "Отсутствует".
                """

                generated_items = self._generate_chunk_with_retry(
                   uploaded_file,
                   prompt,
                   json_schema,
                   progress_callback,
                   chunk_idx,
                   total_chunks,
                   GVPMappingRecord,
                   use_temperature_zero=True,
                )

                if not generated_items:
                   for rec in chunk:
                       fallback_item = {
                           "requisite_code_egs": str(rec.get("Код_Реквизита", rec.get("requisite_code_egs", ""))),
                           "requisite_code_gvp": "Ошибка API",
                           "field_name_gvp": "—",
                           "mapped_values_gvp": {},
                           "derivation_logic": "Ошибка API",
                       }
                       gvp_results.append(fallback_item)
                   continue

                for item in generated_items:
                   payload = dict(item)
                   if payload.get("requisite_code_egs"):
                       gvp_results.append(payload)

                time.sleep(1.0)
        finally:
            if uploaded_file:
                try:
                   self.client.files.delete(name=uploaded_file.name)
                except Exception:
                   pass
            if os.path.exists(temp_path):
                try:
                   os.remove(temp_path)
                except Exception:
                   pass
        return gvp_results

    def translate_formula_with_llm(self, original_formula: str, mapping_dict: dict) -> str:
        """
        Использует LLM для перевода формулы (естественный язык + логика) с учетом словаря маппинга.
        """
        if not original_formula or not mapping_dict:
            return original_formula

        prompt = f"""
        У тебя есть оригинальное условие технического задания для системы ЕГС.
        Твоя задача — переписать это условие для системы ГВП, опираясь на словарь маппинга (соответствие кодов и значений).
        
        Оригинальное условие:
        {original_formula}
        
        Словарь маппинга:
        {json.dumps(mapping_dict, ensure_ascii=False, indent=2)}
        
        ПРАВИЛА:
        1. Найди в тексте все коды ЕГС (например P[Ф1-1.5] или аналогичные).
        2. Замени их на соответствующие коды ГВП из словаря маппинга. Если для реквизита есть маппинг значений, замени значения в условии на новые значения ГВП.
        3. Оставь логические операторы и весь прочий текст условия (например, слова "или", "и", "связанные через логическое", пояснения в скобках) без изменений!
        4. В ответ выведи ТОЛЬКО итоговый адаптированный текст условия, без дополнительных пояснений, маркеров кода или кавычек.
        """
        
        for attempt in range(self.max_retries):
            try:
                response = self.client.models.generate_content(
                   model=self.model_name,
                   contents=[prompt],
                   config=types.GenerateContentConfig(
                       temperature=0.0
                   ),
                )
                if response.text:
                    return response.text.strip()
            except Exception as e:
                time.sleep(2)
                continue
                
        return original_formula