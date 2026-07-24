import os
import re
import shutil
import tempfile
import json
import time

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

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

    def enrich_requisites_with_gemini(self, pdf_path: str, requisite_codes: list, progress_callback=None, batch_size: int = 5) -> list:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF файл не найден: {pdf_path}")

        uploaded_file, temp_path = self._upload_pdf_safe(pdf_path)
        extracted_results = []

        try:
            chunks = [requisite_codes[i:i + batch_size] for i in range(0, len(requisite_codes), batch_size)]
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

                prompt = f"""
                Проанализируй предоставленный PDF-документ (статкарты ЕГС).
                Найди информацию ДЛЯ КАЖДОГО реквизита: {chunk_str}.
                Обязательно найди наименование реквизита и допустимые значения (или ссылку на словарь, если значения в виде словаря).
                Если реквизит отсутствует в документе, укажи это в поле "field_name" как "Отсутствует".
                Сформируй массив JSON-объектов с деталями по каждому из реквизитов.
                """

                for attempt in range(5):
                    try:
                        response = self.client.models.generate_content(
                            model=self.model_name,
                            contents=[uploaded_file, prompt],
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                response_schema=json_schema,
                                temperature=0.1
                            )
                        )
                        if response.text:
                            items = json.loads(response.text)
                            if isinstance(items, list): extracted_results.extend(items)
                            elif isinstance(items, dict): extracted_results.append(items)
                        break
                    except Exception as err:
                        if "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err):
                            wait_sec = 48
                            if progress_callback:
                                progress_callback(chunk_idx, total_chunks, f"Пауза {wait_sec}с (Лимит 429). Попытка {attempt+1}")
                            time.sleep(wait_sec)
                        else:
                            for code in chunk:
                                extracted_results.append({
                                    "requisite_code": code,
                                    "field_name": "Не удалось извлечь (Ошибка API)",
                                    "allowed_values_or_dict": "—"
                                })
                            break
                time.sleep(1.0)
        finally:
            if uploaded_file:
                try: self.client.files.delete(name=uploaded_file.name)
                except: pass
            if os.path.exists(temp_path):
                try: os.remove(temp_path)
                except: pass

        return extracted_results

    def map_to_gvp_with_gemini(self, gvp_pdf_path: str, egs_records: list, progress_callback=None, batch_size: int = 3) -> list:
        """
        Второй этап: принимает список ЕГС-реквизитов и ищет их аналоги в справочниках ГВП.
        """
        if not os.path.exists(gvp_pdf_path):
            raise FileNotFoundError(f"PDF файл ГВП не найден: {gvp_pdf_path}")

        uploaded_file, temp_path = self._upload_pdf_safe(gvp_pdf_path)
        gvp_results = []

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
                        "mapped_values_gvp": {"type": "STRING", "description": "Сопоставленные значения ГВП (несовпадающие отбрасываются)"},
                        "derivation_logic": {"type": "STRING", "description": "Логика трансформации или указание на отсутствие аналога"}
                    },
                    "required": ["requisite_code_egs", "requisite_code_gvp", "field_name_gvp", "mapped_values_gvp", "derivation_logic"]
                }
            }

            for chunk_idx, chunk in enumerate(chunks, 1):
                chunk_json_str = json.dumps(chunk, ensure_ascii=False)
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

                for attempt in range(5):
                    try:
                        response = self.client.models.generate_content(
                            model=self.model_name,
                            contents=[uploaded_file, prompt],
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                response_schema=json_schema,
                                temperature=0.1
                            )
                        )
                        if response.text:
                            items = json.loads(response.text)
                            if isinstance(items, list): gvp_results.extend(items)
                            elif isinstance(items, dict): gvp_results.append(items)
                        break
                    except Exception as err:
                        if "429" in str(err) or "RESOURCE_EXHAUSTED" in str(err):
                            wait_sec = 48
                            if progress_callback: progress_callback(chunk_idx, total_chunks, f"Пауза {wait_sec}с (Лимит).")
                            time.sleep(wait_sec)
                        else:
                            for rec in chunk:
                                gvp_results.append({
                                    "requisite_code_egs": rec["Код_Реквизита"],
                                    "requisite_code_gvp": "Ошибка API",
                                    "field_name_gvp": "—",
                                    "mapped_values_gvp": "—",
                                    "derivation_logic": str(err)
                                })
                            break
                time.sleep(1.0)
        finally:
            if uploaded_file:
                try: self.client.files.delete(name=uploaded_file.name)
                except: pass
            if os.path.exists(temp_path):
                try: os.remove(temp_path)
                except: pass

        return gvp_results