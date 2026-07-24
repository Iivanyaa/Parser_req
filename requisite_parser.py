import os
import sys
import re
import shutil
import tempfile
import json
import time
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class GeminiPDFExtractor:
    """
    Класс для отправки PDF-файла со статкартами и справочниками ЕГС в Gemini API.
    Файл загружается один раз, после чего осуществляется пакетный поиск
    группами реквизитов с авто-повтором при превышении лимитов API (429).
    """
    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash-lite"):
        if not GENAI_AVAILABLE:
            raise ImportError(
                "Библиотека google-genai не установлена. "
                "Установите её командой: pip install google-genai"
            )
        self.api_key = api_key
        self.model_name = model_name
        self.client = genai.Client(api_key=self.api_key)

    def enrich_requisites_with_gemini(self, pdf_path: str, requisite_codes: list, progress_callback=None, batch_size: int = 5) -> list:
        """
        Загружает PDF-файл в Gemini API, итерируется по группам реквизитов (по batch_size штук),
        автоматически обрабатывает ошибку 429 (Quota Exceeded) с выжиданием паузы и возвращает результаты.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF файл не найден: {pdf_path}")

        temp_dir = tempfile.gettempdir()
        temp_ascii_pdf = os.path.join(temp_dir, "temp_gemini_upload.pdf")
        
        try:
            shutil.copy2(pdf_path, temp_ascii_pdf)
            upload_target = temp_ascii_pdf
        except Exception as copy_err:
            print(f"[!] Предупреждение: Не удалось создать временный ASCII-файл ({copy_err}), запуск с оригинальным путем.")
            upload_target = pdf_path

        uploaded_file = None
        extracted_results = []

        try:
            print(f"[+] Загрузка PDF в Gemini API: {upload_target}")
            uploaded_file = self.client.files.upload(file=upload_target)
            print("[+] Файл успешно загружен в Gemini. Начинаем пакетную обработку реквизитов...")

            # Разбиваем реквизиты на пакеты (по 5 штук)
            chunks = [requisite_codes[i:i + batch_size] for i in range(0, len(requisite_codes), batch_size)]
            total_chunks = len(chunks)

            # Массив объектов в JSON-схеме
            json_schema = {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "requisite_code": {"type": "STRING", "description": "Код реквизита"},
                        "field_name": {"type": "STRING", "description": "Полное наименование поля из статкарты"},
                        "dictionary_number": {"type": "STRING", "description": "Номер справочника ('16', '14', '33' или 'Отсутствует')"},
                        "dictionary_mapping_detail": {"type": "STRING", "description": "Детальный разбор кодов, диапазонов и масок"},
                        "allowed_values_or_dict": {"type": "STRING", "description": "Допустимые значения"},
                        "page_number": {"type": "STRING", "description": "Номер страницы PDF"},
                        "gvp_mapping_note": {"type": "STRING", "description": "Инструкция по сопоставлению со словарем ГВП"}
                    },
                    "required": [
                        "requisite_code", 
                        "field_name", 
                        "dictionary_number", 
                        "dictionary_mapping_detail", 
                        "allowed_values_or_dict", 
                        "page_number", 
                        "gvp_mapping_note"
                    ]
                }
            }

            for chunk_idx, chunk in enumerate(chunks, 1):
                chunk_str = ", ".join(chunk)
                if progress_callback:
                    progress_callback(chunk_idx, total_chunks, f"Пакет {chunk_idx}/{total_chunks} [{chunk_str}]")

                prompt = f"""
                Проанализируй предоставленный PDF-документ со статистическими карточками и справочниками ЕГС.
                Найди в документе точную информацию ДЛЯ КАЖДОГО из следующих реквизитов: {chunk_str}.

                ОСОБОЕ ВНИМАНИЕ УДЕЛИТЬ АНАЛИЗУ И СОПОСТАВЛЕНИЮ СПРАВОЧНИКОВ:
                1. Справочник № 16 (Основания принятия решений, прекращения, приостановления, возобновления):
                   - Определи значения кодов (например: 01, 08, 12-18, 20, 21, 25, 26, 29, 31, 35, 39, 40, 61, 62 и т.д.).
                   - Опиши логику объединения кодов (диапазоны, списки через 'или' / 'и') и укажи, как эти решения транслируются в учетные категории Военной прокуратуры (ГВП).
                2. Справочник № 14 (Предметы/Виды преступлений, статьи УК РФ, кодификаторы):
                   - Обрати внимание на маски кодов (например, '0?0001', '???002', '0?0158') и диапазоны кодов ('???006-???008').
                   - Раскрой значение регулярных масок '?' и распиши расшифровку категорий для сопоставления со словарем статей и категорий преступлений ГВП.
                3. Справочник № 33 и иные специализированные словари:
                   - Опиши допустимый перечень значений, структуру кодирования и правила маппинга в ГВП.

                Сформируй массив JSON-объектов с деталями по каждому из реквизитов: {chunk_str}.
                """

                # Цикл повторных попыток при 429
                max_retries = 5
                for attempt in range(max_retries):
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
                            if isinstance(items, list):
                                extracted_results.extend(items)
                            elif isinstance(items, dict):
                                extracted_results.append(items)
                        break  # Успешное выполнение, выходим из цикла retry

                    except Exception as item_err:
                        err_str = str(item_err)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            # Извлекаем время ожидания из текста ошибки или ставим 48 секунд по умолчанию
                            match = re.search(r'retry in (\d+)', err_str, re.IGNORECASE) or re.search(r'retryDelay[\'"]?:\s*[\'"]?(\d+)', err_str, re.IGNORECASE)
                            wait_sec = int(match.group(1)) + 2 if match else 48
                            
                            if progress_callback:
                                progress_callback(chunk_idx, total_chunks, f"Пауза {wait_sec} сек (Превышен лимит API 429)... Попытка {attempt + 1}/{max_retries}")
                            
                            time.sleep(wait_sec)
                        else:
                            print(f"[!] Ошибка обработки пакета {chunk}: {err_str}")
                            for code in chunk:
                                extracted_results.append({
                                    "requisite_code": code,
                                    "field_name": "Не удалось извлечь (Ошибка API)",
                                    "dictionary_number": "—",
                                    "dictionary_mapping_detail": err_str,
                                    "allowed_values_or_dict": "—",
                                    "page_number": "—",
                                    "gvp_mapping_note": "Проверить вручную"
                                })
                            break

                time.sleep(1.0)  # Пауза между пакетами

        except Exception as e:
            err_msg = str(e)
            print(f"[!] Критическая ошибка Gemini API: {err_msg}")
            raise RuntimeError(f"Ошибка Gemini API: {err_msg}")

        finally:
            if uploaded_file is not None:
                try:
                    self.client.files.delete(name=uploaded_file.name)
                    print("[+] Временный файл удален из хранилища Gemini.")
                except Exception:
                    pass
            if os.path.exists(temp_ascii_pdf):
                try:
                    os.remove(temp_ascii_pdf)
                except Exception:
                    pass

        return extracted_results


class TZParserEngine:
    """
    Основной движок анализа ТЗ: загрузка Excel, извлечение реквизитов,
    раскрытие диапазонов/масок и объединение с данными из Gemini.
    """
    def __init__(self):
        self.req_pattern = re.compile(r'[PРpр]\[(.*?)\]')
        self.dict_pattern = re.compile(r'справочник[у]?\s*(\d+)', re.IGNORECASE)

    def extract_requisites_from_column(self, df: pd.DataFrame, column_name: str):
        """
        Итерируется по столбцу DataFrame, извлекает реквизиты,
        структурирует условия и подсчитывает статистику использования.
        """
        structured_data = []
        requisite_usage_count = {}
        dictionary_references = set()

        for idx, cell_value in enumerate(df[column_name]):
            text = str(cell_value).strip()
            if not text or text.lower() == 'nan':
                continue

            # Поиск кодов реквизитов
            found_raw = self.req_pattern.findall(text)
            standardized_in_row = []

            for raw_req in found_raw:
                clean_code = raw_req.strip()
                full_req_str = f"P[{clean_code}]"
                standardized_in_row.append(full_req_str)

                # Подсчет уникальных упоминаний
                requisite_usage_count[full_req_str] = requisite_usage_count.get(full_req_str, 0) + 1

            # Поиск упоминаний справочников в тексте условия
            dicts_found = self.dict_pattern.findall(text)
            for d in dicts_found:
                dictionary_references.add(d)

            if standardized_in_row:
                structured_data.append({
                    "Индекс_строки": idx + 1,
                    "Исходный_текст_условия": text,
                    "Найденные_реквизиты": ", ".join(standardized_in_row),
                    "Количество_реквизитов": len(standardized_in_row)
                })

        unique_reqs_list = []
        for req_code, count in sorted(requisite_usage_count.items()):
            inner_code = req_code[2:-1]
            dict_match = self.dict_pattern.search(inner_code)
            dict_num = dict_match.group(1) if dict_match else "Не указан"

            unique_reqs_list.append({
                "Код_Реквизита": req_code,
                "Чистый_Код": inner_code,
                "Частота_Использования": count,
                "Связано_со_справочником": dict_num,
                "Наименование_Поля_ЕГС": "Ожидает синхронизации PDF...",
                "Номер_Справочника_PDF": "—",
                "Детализация_Справочника_PDF": "—",
                "Допустимые_Значения": "—",
                "Страница_в_PDF": "—",
                "Инструкция_Маппинга_ГВП": "—"
            })

        return (
            pd.DataFrame(structured_data),
            pd.DataFrame(unique_reqs_list),
            sorted(list(dictionary_references))
        )

    def merge_gemini_results(self, df_unique: pd.DataFrame, gemini_data: list) -> pd.DataFrame:
        """
        Объединяет таблицу уникальных реквизитов с полученными от Gemini данными из PDF.
        """
        gemini_dict = {}
        for item in gemini_data:
            code = item.get("requisite_code", "").strip()
            if not code.startswith("P[") and not code.startswith("Р["):
                code = f"P[{code}]"
            gemini_dict[code] = item

        for idx, row in df_unique.iterrows():
            code = row["Код_Реквизита"]
            matched = gemini_dict.get(code)
            
            if not matched:
                clean_code = row["Чистый_Код"]
                for g_key, g_val in gemini_dict.items():
                    if clean_code in g_key or g_key in code:
                        matched = g_val
                        break

            if matched:
                df_unique.at[idx, "Наименование_Поля_ЕГС"] = matched.get("field_name", "Не указано")
                df_unique.at[idx, "Номер_Справочника_PDF"] = matched.get("dictionary_number", "—")
                df_unique.at[idx, "Детализация_Справочника_PDF"] = matched.get("dictionary_mapping_detail", "—")
                df_unique.at[idx, "Допустимые_Значения"] = matched.get("allowed_values_or_dict", "—")
                df_unique.at[idx, "Страница_в_PDF"] = str(matched.get("page_number", "—"))
                df_unique.at[idx, "Инструкция_Маппинга_ГВП"] = matched.get("gvp_mapping_note", "—")

        return df_unique


class ParserGUI:
    """
    Графический интерфейс пользователя на Tkinter для управления
    процессом анализа Excel, вызова Gemini API и экспорта результатов.
    """
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Автоматизированный парсер ТЗ и сопоставитель реквизитов ЕГС / ГВП")
        self.root.geometry("1100x750")
        self.root.minsize(900, 600)

        self.engine = TZParserEngine()
        self.excel_df_dict = {}
        self.current_df_structured = pd.DataFrame()
        self.current_df_unique = pd.DataFrame()

        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        files_frame = ttk.LabelFrame(main_frame, text=" 1. Настройка входных файлов и API ", padding="10")
        files_frame.pack(fill=tk.X, pady=5)

        # 1. Выбор Excel
        ttk.Label(files_frame, text="Файл ТЗ (Excel):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.excel_path_var = tk.StringVar()
        ttk.Entry(files_frame, textvariable=self.excel_path_var, width=65).grid(row=0, column=1, padx=5, pady=2)
        ttk.Button(files_frame, text="Обзор...", command=self._browse_excel).grid(row=0, column=2, pady=2)

        # Выбор листа и столбца
        ttk.Label(files_frame, text="Лист Excel:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.sheet_var = tk.StringVar()
        self.sheet_combo = ttk.Combobox(files_frame, textvariable=self.sheet_var, state="readonly", width=25)
        self.sheet_combo.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        self.sheet_combo.bind("<<ComboboxSelected>>", self._on_sheet_selected)

        ttk.Label(files_frame, text="Столбец ТЗ:").grid(row=1, column=1, sticky=tk.E, pady=2)
        self.col_var = tk.StringVar()
        self.col_combo = ttk.Combobox(files_frame, textvariable=self.col_var, state="readonly", width=25)
        self.col_combo.grid(row=1, column=1, sticky=tk.E, padx=170, pady=2)

        # 2. Выбор PDF
        ttk.Label(files_frame, text="Статкарты (PDF):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.pdf_path_var = tk.StringVar()
        ttk.Entry(files_frame, textvariable=self.pdf_path_var, width=65).grid(row=2, column=1, padx=5, pady=2)
        ttk.Button(files_frame, text="Обзор...", command=self._browse_pdf).grid(row=2, column=2, pady=2)

        # 3. Ключ Gemini API
        ttk.Label(files_frame, text="Gemini API Key:").grid(row=3, column=0, sticky=tk.W, pady=2)
        self.api_key_var = tk.StringVar(value=os.environ.get("GEMINI_API_KEY", ""))
        ttk.Entry(files_frame, textvariable=self.api_key_var, show="*", width=65).grid(row=3, column=1, padx=5, pady=2)

        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=10)

        self.btn_run = ttk.Button(btn_frame, text="⚡ Запустить итеративный анализ Gemini", command=self._run_analysis)
        self.btn_run.pack(side=tk.LEFT, padx=5)

        self.btn_export = ttk.Button(btn_frame, text="💾 Экспортировать результаты в Excel", command=self._export_excel, state=tk.DISABLED)
        self.btn_export.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="Готов к работе.")
        ttk.Label(btn_frame, textvariable=self.status_var, font=("Helvetica", 9, "italic")).pack(side=tk.RIGHT, padx=5)

        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=5)

        self.tab_gvp = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_gvp, text="Таблица маппинга ГВП")
        self.tree_gvp = self._create_treeview(self.tab_gvp)

        self.tab_struct = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_struct, text="Структура условий ТЗ")
        self.tree_struct = self._create_treeview(self.tab_struct)

        self.tab_unique = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_unique, text="Реестр реквизитов")
        self.tree_unique = self._create_treeview(self.tab_unique)

    def _create_treeview(self, parent_frame):
        frame = ttk.Frame(parent_frame)
        frame.pack(fill=tk.BOTH, expand=True)

        tree = ttk.Treeview(frame, show="headings", selectmode="browse")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        return tree

    def _browse_excel(self):
        path = filedialog.askopenfilename(filetypes=[("Excel Files", "*.xlsx *.xls")])
        if not path:
            return
        self.excel_path_var.set(path)
        try:
            excel_file = pd.ExcelFile(path)
            self.excel_df_dict = {sheet: excel_file.parse(sheet) for sheet in excel_file.sheet_names}
            sheets = list(self.excel_df_dict.keys())
            self.sheet_combo['values'] = sheets
            if sheets:
                self.sheet_combo.current(0)
                self._on_sheet_selected(None)
            self.status_var.set(f"Excel успешно загружен. Листов: {len(sheets)}")
        except Exception as e:
            messagebox.showerror("Ошибка загрузки Excel", str(e))

    def _on_sheet_selected(self, event):
        selected_sheet = self.sheet_var.get()
        if selected_sheet in self.excel_df_dict:
            df = self.excel_df_dict[selected_sheet]
            columns = [str(c) for c in df.columns]
            self.col_combo['values'] = columns
            if columns:
                self.col_combo.current(0)

    def _browse_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("PDF Documents", "*.pdf")])
        if path:
            self.pdf_path_var.set(path)

    def _run_analysis(self):
        excel_path = self.excel_path_var.get().strip()
        sheet_name = self.sheet_var.get().strip()
        col_name = self.col_var.get().strip()
        pdf_path = self.pdf_path_var.get().strip()
        api_key = self.api_key_var.get().strip()

        if not excel_path or not os.path.exists(excel_path):
            messagebox.showwarning("Предупреждение", "Пожалуйста, укажите верный путь к Excel-файлу ТЗ.")
            return

        if not col_name or sheet_name not in self.excel_df_dict:
            messagebox.showwarning("Предупреждение", "Выберите корректный лист и столбец Excel.")
            return

        try:
            self.status_var.set("1/3. Извлечение уникальных реквизитов из ТЗ...")
            self.root.update()

            df_source = self.excel_df_dict[sheet_name]
            df_struct, df_unique, dict_refs = self.engine.extract_requisites_from_column(df_source, col_name)

            self.current_df_structured = df_struct
            self.current_df_unique = df_unique

            # Если указаны PDF и API Key — запускаем Gemini
            if pdf_path and api_key:
                if not GENAI_AVAILABLE:
                    messagebox.showerror("Ошибка", "Модуль google-genai не установлен!")
                    return

                requisite_codes = df_unique["Код_Реквизита"].tolist()
                extractor = GeminiPDFExtractor(api_key=api_key)

                # Callback для отображения динамического прогресса
                def update_progress(curr, total, code):
                    self.status_var.set(f"2/3. Gemini анализ ({curr}/{total}): {code}")
                    self.root.update()

                gemini_data = extractor.enrich_requisites_with_gemini(
                    pdf_path=pdf_path,
                    requisite_codes=requisite_codes,
                    progress_callback=update_progress
                )

                # Объединяем полученные данные
                df_unique = self.engine.merge_gemini_results(df_unique, gemini_data)
                self.current_df_unique = df_unique
                self.status_var.set("3/3. Анализ Gemini и сопоставление успешно завершены!")
            else:
                self.status_var.set("Парсинг ТЗ завершен (без запуска Gemini PDF).")

            # Отображаем данные в таблицах GUI
            self._update_treeview(self.tree_struct, self.current_df_structured)
            self._update_treeview(self.tree_unique, self.current_df_unique)
            self._update_treeview(self.tree_gvp, self.current_df_unique)

            self.btn_export.config(state=tk.NORMAL)
            messagebox.showinfo("Успех", f"Обработка завершена! Найдено уникальных реквизитов: {len(self.current_df_unique)}")

        except Exception as err:
            err_msg = str(err)
            self.status_var.set("Ошибка при обработке.")
            messagebox.showerror("Ошибка обработки", err_msg)

    def _update_treeview(self, tree: ttk.Treeview, df: pd.DataFrame):
        tree.delete(*tree.get_children())
        if df.empty:
            return

        tree["columns"] = list(df.columns)
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=150, anchor=tk.W)

        for _, row in df.iterrows():
            values = [str(val) for val in row.values]
            tree.insert("", tk.END, values=values)

    def _export_excel(self):
        if self.current_df_unique.empty and self.current_df_structured.empty:
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel Workbook", "*.xlsx")]
        )
        if not save_path:
            return

        try:
            with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                if not self.current_df_unique.empty:
                    self.current_df_unique.to_excel(writer, sheet_name="Маппинг_ГВП", index=False)
                    self.current_df_unique.to_excel(writer, sheet_name="Реестр_Реквизитов", index=False)
                if not self.current_df_structured.empty:
                    self.current_df_structured.to_excel(writer, sheet_name="Структура_Условий_ТЗ", index=False)

            messagebox.showinfo("Сохранение", f"Результаты успешно сохранены в файл:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))


def main():
    """
    Точка входа в программу (GUI / CLI).
    """
    if len(sys.argv) > 1:
        excel_path = sys.argv[1]
        sheet_name = sys.argv[2]
        col_name = sys.argv[3]
        pdf_path = sys.argv[4] if len(sys.argv) > 4 else ""
        output_path = sys.argv[5] if len(sys.argv) > 5 else "result_mapping.xlsx"
        api_key = sys.argv[6] if len(sys.argv) > 6 else os.environ.get("GEMINI_API_KEY", "")

        print(f"[+] CLI запуск для файла: {excel_path}")
        engine = TZParserEngine()
        df_source = pd.read_excel(excel_path, sheet_name=sheet_name)
        df_struct, df_unique, _ = engine.extract_requisites_from_column(df_source, col_name)

        if pdf_path and api_key and GENAI_AVAILABLE:
            extractor = GeminiPDFExtractor(api_key=api_key)
            req_codes = df_unique["Код_Реквизита"].tolist()
            
            def cli_progress(curr, total, code):
                print(f"[{curr}/{total}] Анализ реквизита: {code}")

            gemini_res = extractor.enrich_requisites_with_gemini(pdf_path, req_codes, progress_callback=cli_progress)
            df_unique = engine.merge_gemini_results(df_unique, gemini_res)

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df_unique.to_excel(writer, sheet_name="Маппинг_ГВП", index=False)
            df_struct.to_excel(writer, sheet_name="Структура_Условий_ТЗ", index=False)

        print(f"[+] CLI анализ успешно завершен. Результат: {output_path}")
    else:
        root = tk.Tk()
        app = ParserGUI(root)
        root.mainloop()


if __name__ == "__main__":
    main()