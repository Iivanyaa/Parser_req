import os
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import ttk, filedialog, messagebox
import pandas as pd

from tz_engine import TZParserEngine
from gemini_extractor import GeminiPDFExtractor, GENAI_AVAILABLE

class ParserGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Парсер ЕГС -> ГВП (Human-in-the-Loop)")
        self.root.geometry("1300x850")
        
        self.engine = TZParserEngine()
        self.excel_df_dict = {}
        self.current_df_structured = pd.DataFrame()
        self.current_df_unique = pd.DataFrame()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._is_busy = False

        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        files_frame = ttk.LabelFrame(main_frame, text=" 1. Файлы и настройки ", padding="10")
        files_frame.pack(fill=tk.X, pady=5)

        # Excel EGS
        ttk.Label(files_frame, text="Файл ТЗ (Excel):").grid(row=0, column=0, sticky=tk.W)
        self.excel_path_var = tk.StringVar()
        ttk.Entry(files_frame, textvariable=self.excel_path_var, width=50).grid(row=0, column=1, padx=5, pady=2)
        ttk.Button(files_frame, text="Обзор...", command=self._browse_excel).grid(row=0, column=2)

        self.sheet_var = tk.StringVar()
        self.sheet_combo = ttk.Combobox(files_frame, textvariable=self.sheet_var, state="readonly", width=20)
        self.sheet_combo.grid(row=0, column=3, padx=5)
        self.sheet_combo.bind("<<ComboboxSelected>>", self._on_sheet_selected)

        self.col_var = tk.StringVar()
        self.col_combo = ttk.Combobox(files_frame, textvariable=self.col_var, state="readonly", width=20)
        self.col_combo.grid(row=0, column=4, padx=5)

        # PDFs
        ttk.Label(files_frame, text="PDF Статкарты (ЕГС):").grid(row=1, column=0, sticky=tk.W)
        self.pdf_egs_var = tk.StringVar()
        ttk.Entry(files_frame, textvariable=self.pdf_egs_var, width=50).grid(row=1, column=1, padx=5, pady=2)
        ttk.Button(files_frame, text="Обзор...", command=lambda: self._browse_pdf(self.pdf_egs_var)).grid(row=1, column=2)

        ttk.Label(files_frame, text="PDF Статкарты (ГВП):").grid(row=2, column=0, sticky=tk.W)
        self.pdf_gvp_var = tk.StringVar()
        ttk.Entry(files_frame, textvariable=self.pdf_gvp_var, width=50).grid(row=2, column=1, padx=5, pady=2)
        ttk.Button(files_frame, text="Обзор...", command=lambda: self._browse_pdf(self.pdf_gvp_var)).grid(row=2, column=2)

        ttk.Label(files_frame, text="Gemini API Key:").grid(row=3, column=0, sticky=tk.W)
        self.api_key_var = tk.StringVar(value=os.environ.get("GEMINI_API_KEY", ""))
        ttk.Entry(files_frame, textvariable=self.api_key_var, show="*", width=50).grid(row=3, column=1, padx=5, pady=2)

        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=10)

        self.btn_step1 = ttk.Button(btn_frame, text="Шаг 1: Извлечь ЕГС", command=self._step1_egs)
        self.btn_step1.pack(side=tk.LEFT, padx=2)

        self.btn_step2 = ttk.Button(btn_frame, text="Шаг 2: Маппинг с ГВП", command=self._step2_gvp, state=tk.DISABLED)
        self.btn_step2.pack(side=tk.LEFT, padx=2)

        self.btn_step3 = ttk.Button(btn_frame, text="Шаг 3: Адаптировать ТЗ", command=self._step3_tz, state=tk.DISABLED)
        self.btn_step3.pack(side=tk.LEFT, padx=2)

        self.btn_export = ttk.Button(btn_frame, text="💾 Экспорт", command=self._export_excel, state=tk.DISABLED)
        self.btn_export.pack(side=tk.RIGHT, padx=5)

        self.status_var = tk.StringVar(value="Ожидание действий...")
        ttk.Label(btn_frame, textvariable=self.status_var, font=("Helvetica", 9, "italic")).pack(side=tk.RIGHT, padx=15)

        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_mapping = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_mapping, text="Таблица маппинга (Двойной клик для редактирования)")
        self.tree_mapping = self._create_treeview(self.tab_mapping, editable=True)

        self.tab_tz = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_tz, text="Структура ТЗ")
        self.tree_tz = self._create_treeview(self.tab_tz, editable=False)

    def _create_treeview(self, parent, editable=False):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        tree = ttk.Treeview(frame, show="headings")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        if editable:
            tree.bind("<Double-1>", lambda e: self._on_tree_double_click(e, tree))
            # Правый клик для быстрой верификации
            tree.bind("<Button-3>", lambda e: self._toggle_verification(e, tree))
        return tree

    def _on_tree_double_click(self, event, tree):
        region = tree.identify("region", event.x, event.y)
        if region != "cell": return
        
        item = tree.selection()[0]
        column = tree.identify_column(event.x)
        col_idx = int(column[1:]) - 1
        col_name = tree["columns"][col_idx]
        
        x, y, w, h = tree.bbox(item, column)
        value = tree.set(item, column)
        
        entry = ttk.Entry(tree)
        entry.place(x=x, y=y, width=w, height=h)
        entry.insert(0, value)
        entry.focus_set()

        def save_edit(evt):
            new_val = entry.get()
            tree.set(item, column, new_val)
            
            # Ищем индекс строки в датафрейме (считаем, что порядок совпадает)
            idx = tree.index(item)
            if not self.current_df_unique.empty:
                self.current_df_unique.at[idx, col_name] = new_val
            entry.destroy()

        entry.bind("<Return>", save_edit)
        entry.bind("<FocusOut>", save_edit)
        entry.bind("<Escape>", lambda e: entry.destroy())

    def _toggle_verification(self, event, tree):
        item = tree.identify_row(event.y)
        if not item: return
        idx = tree.index(item)
        
        # Переключаем статус Проверено_ЕГС и Проверено_ГВП по очереди
        curr_egs = self.current_df_unique.at[idx, "Проверено_ЕГС"]
        new_egs = "Да" if curr_egs != "Да" else "Нет"
        self.current_df_unique.at[idx, "Проверено_ЕГС"] = new_egs
        
        curr_gvp = self.current_df_unique.at[idx, "Проверено_ГВП"]
        if new_egs == "Да":
             new_gvp = "Да" if curr_gvp != "Да" else "Нет"
             self.current_df_unique.at[idx, "Проверено_ГВП"] = new_gvp
             
        self._refresh_tree(tree, self.current_df_unique)

    def _set_busy(self, busy: bool):
        self._is_busy = busy
        self.btn_step1.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.btn_step2.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.btn_step3.config(state=tk.DISABLED if busy else tk.NORMAL)
        self.btn_export.config(state=tk.DISABLED if busy else tk.NORMAL)

    def _background_runner(self, worker_fn, on_done, title: str):
        if self._is_busy:
            return
        self._set_busy(True)
        self.status_var.set(title)
        future = self.executor.submit(worker_fn)
        future.add_done_callback(lambda done: self.root.after(0, self._complete_background, done, on_done))

    def _complete_background(self, future, on_done):
        try:
            result = future.result()
        except Exception as exc:
            self._set_busy(False)
            self.status_var.set(f"Ошибка: {exc}")
            messagebox.showerror("Ошибка", str(exc))
            return

        on_done(result)
        self._set_busy(False)

    def _browse_excel(self):
        path = filedialog.askopenfilename(filetypes=[("Excel", "*.xlsx *.xls")])
        if path:
            self.excel_path_var.set(path)
            xl = pd.ExcelFile(path)
            self.excel_df_dict = {s: xl.parse(s) for s in xl.sheet_names}
            self.sheet_combo['values'] = list(self.excel_df_dict.keys())
            if self.sheet_combo['values']: self.sheet_combo.current(0)
            self._on_sheet_selected(None)

    def _on_sheet_selected(self, event):
        s = self.sheet_var.get()
        if s in self.excel_df_dict:
            self.col_combo['values'] = [str(c) for c in self.excel_df_dict[s].columns]
            if self.col_combo['values']: self.col_combo.current(0)

    def _browse_pdf(self, var):
        path = filedialog.askopenfilename(filetypes=[("PDF", "*.pdf")])
        if path: var.set(path)

    def _refresh_tree(self, tree, df):
        tree.delete(*tree.get_children())
        tree["columns"] = list(df.columns)
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=120, anchor=tk.W)
        for _, row in df.iterrows():
            tree.insert("", tk.END, values=[str(v) for v in row.values])

    def _step1_egs(self):
        ep, s, c, pdf, key = self.excel_path_var.get(), self.sheet_var.get(), self.col_var.get(), self.pdf_egs_var.get(), self.api_key_var.get()
        if not ep or not s or not c:
            return messagebox.showerror("Ошибка", "Выберите Excel, лист и столбец.")

        self._background_runner(
            lambda: self._perform_step1(pdf, key, s, c),
            self._finish_step1,
            "Шаг 1: Извлекаю ЕГС..."
        )

    def _perform_step1(self, pdf: str, key: str, sheet_name: str, column_name: str):
        df_src = self.excel_df_dict[sheet_name]
        df_st, df_un = self.engine.extract_requisites_from_column(df_src, column_name)

        if pdf and key and GENAI_AVAILABLE:
            extr = GeminiPDFExtractor(key)
            reqs = df_un["Код_Реквизита"].tolist()

            def prog(cur, tot, txt):
                print(txt)

            res = extr.enrich_requisites_with_gemini(pdf, reqs, prog)
            df_un = self.engine.merge_egs_results(df_un, res)

        return df_st, df_un

    def _finish_step1(self, result):
        df_st, df_un = result
        self.current_df_structured = df_st
        self.current_df_unique = df_un
        self._refresh_tree(self.tree_mapping, self.current_df_unique)
        self._refresh_tree(self.tree_tz, self.current_df_structured)

        self.btn_step2.config(state=tk.NORMAL)
        self.btn_export.config(state=tk.NORMAL)
        self.status_var.set("Шаг 1 завершен. Проверьте данные и нажмите Шаг 2.")

    def _step2_gvp(self):
        pdf_gvp, key = self.pdf_gvp_var.get(), self.api_key_var.get()
        if not pdf_gvp or not key:
            return messagebox.showerror("Ошибка", "Необходим PDF ГВП и API ключ.")

        self._background_runner(
            lambda: self._perform_step2(pdf_gvp, key),
            self._finish_step2,
            "Шаг 2: Маппинг с ГВП..."
        )

    def _perform_step2(self, pdf_gvp: str, key: str):
        records_to_map = []
        for _, row in self.current_df_unique.iterrows():
            records_to_map.append({
                "Код_Реквизита": row["Код_Реквизита"],
                "Наименование_ЕГС": row["Наименование_ЕГС"],
                "Значения_ЕГС": row["Значения_ЕГС"]
            })

        extr = GeminiPDFExtractor(key)

        def prog(cur, tot, txt):
            print(txt)

        gvp_res = extr.map_to_gvp_with_gemini(pdf_gvp, records_to_map, prog)
        return self.engine.merge_gvp_results(self.current_df_unique.copy(), gvp_res)

    def _finish_step2(self, result):
        self.current_df_unique = result
        self._refresh_tree(self.tree_mapping, self.current_df_unique)
        self.btn_step3.config(state=tk.NORMAL)
        self.status_var.set("Шаг 2 завершен. Проверьте маппинг ГВП.")

    def _step3_tz(self):
        self._background_runner(
            self._perform_step3,
            self._finish_step3,
            "Перестройка логических условий ТЗ..."
        )

    def _perform_step3(self):
        key = self.api_key_var.get()
        extr = GeminiPDFExtractor(key) if key and GENAI_AVAILABLE else None
        return self.engine.translate_tz_conditions(
            self.current_df_structured.copy(),
            self.current_df_unique.copy(),
            llm_extractor=extr
        )

    def _finish_step3(self, result):
        self.current_df_structured = result
        self._refresh_tree(self.tree_tz, self.current_df_structured)
        self.status_var.set("ТЗ адаптировано! Готово к экспорту.")

    def _export_excel(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if p:
            with pd.ExcelWriter(p) as w:
                self.current_df_unique.to_excel(w, sheet_name="Маппинг", index=False)
                self.current_df_structured.to_excel(w, sheet_name="ТЗ_ГВП", index=False)
            messagebox.showinfo("Готово", f"Сохранено в {p}")