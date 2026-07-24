import os
import sys
import pandas as pd
import tkinter as tk

from tz_engine import TZParserEngine
from gemini_extractor import GeminiPDFExtractor, GENAI_AVAILABLE
from gui import ParserGUI

def main():
    """
    Точка входа в программу.
    Поддерживает запуск через CLI (передача аргументов) и GUI.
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

            # --- ДОБАВЛЕННЫЙ БЛОК: Глобальный цикл повторных проверок ---
            max_retry_passes = 3
            for pass_num in range(1, max_retry_passes + 1):
                unresolved_mask = df_unique["Наименование_Поля_ЕГС"].isin(
                    ["Ожидает синхронизации PDF...", "Не удалось извлечь (Ошибка API)"]
                )
                
                if not unresolved_mask.any():
                    break
                    
                unresolved_codes = df_unique.loc[unresolved_mask, "Код_Реквизита"].tolist()
                print(f"[!] Найдено {len(unresolved_codes)} нераспознанных реквизитов. Запуск доп. итерации {pass_num}/{max_retry_passes}...")
                
                def cli_progress_retry(curr, total, code):
                    print(f"[Повтор {pass_num}] [{curr}/{total}] Анализ реквизита: {code}")

                retry_res = extractor.enrich_requisites_with_gemini(
                    pdf_path=pdf_path, 
                    requisite_codes=unresolved_codes, 
                    progress_callback=cli_progress_retry,
                    batch_size=3
                )
                df_unique = engine.merge_gemini_results(df_unique, retry_res)

            # Финальная очистка
            final_unresolved = df_unique["Наименование_Поля_ЕГС"].isin(
                ["Ожидает синхронизации PDF...", "Не удалось извлечь (Ошибка API)"]
            )
            if final_unresolved.any():
                df_unique.loc[final_unresolved, "Наименование_Поля_ЕГС"] = "Не найдено в PDF (проверить вручную)"
            # --- КОНЕЦ ДОБАВЛЕННОГО БЛОКА ---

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