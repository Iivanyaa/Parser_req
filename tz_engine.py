import re
import pandas as pd

class TZParserEngine:
    """
    Движок для извлечения реквизитов, мержа данных и адаптации ТЗ.
    """
    def __init__(self):
        self.req_pattern = re.compile(r'[PРpр]\[(.*?)\]')
        self.dict_pattern = re.compile(r'справочник[у]?\s*(\d+)', re.IGNORECASE)

    def extract_requisites_from_column(self, df: pd.DataFrame, column_name: str):
        structured_data = []
        requisite_usage_count = {}

        for idx, cell_value in enumerate(df[column_name]):
            text = str(cell_value).strip()
            if not text or text.lower() == 'nan': continue

            found_raw = self.req_pattern.findall(text)
            standardized_in_row = []

            for raw_req in found_raw:
                clean_code = raw_req.strip()
                full_req_str = f"P[{clean_code}]"
                standardized_in_row.append(full_req_str)
                requisite_usage_count[full_req_str] = requisite_usage_count.get(full_req_str, 0) + 1

            if standardized_in_row:
                structured_data.append({
                    "Индекс_строки": idx + 1,
                    "Исходный_текст_условия": text,
                    "Найденные_реквизиты_ЕГС": ", ".join(standardized_in_row),
                    "Адаптированный_текст_ГВП": "Ожидает генерации..."
                })

        unique_reqs_list = []
        for req_code, count in sorted(requisite_usage_count.items()):
            inner_code = req_code[2:-1]
            unique_reqs_list.append({
                "Код_Реквизита": req_code,
                "Чистый_Код": inner_code,
                "Частота": count,
                "Наименование_ЕГС": "Ожидает...",
                "Значения_ЕГС": "—",
                "Проверено_ЕГС": "Нет",
                "Код_ГВП": "—",
                "Наименование_ГВП": "—",
                "Значения_ГВП": "—",
                "Логика_Трансформации": "—",
                "Проверено_ГВП": "Нет"
            })

        return pd.DataFrame(structured_data), pd.DataFrame(unique_reqs_list)

    def merge_egs_results(self, df_unique: pd.DataFrame, gemini_data: list) -> pd.DataFrame:
        gemini_dict = {item.get("requisite_code", "").strip(): item for item in gemini_data}
        for idx, row in df_unique.iterrows():
            code = row["Код_Реквизита"]
            matched = gemini_dict.get(code)
            if not matched:
                clean_code = row["Чистый_Код"]
                for g_key, g_val in gemini_dict.items():
                    if clean_code in g_key:
                        matched = g_val
                        break
            if matched:
                df_unique.at[idx, "Наименование_ЕГС"] = matched.get("field_name", "Не указано")
                df_unique.at[idx, "Значения_ЕГС"] = matched.get("allowed_values_or_dict", "—")
        return df_unique

    def merge_gvp_results(self, df_unique: pd.DataFrame, gvp_data: list) -> pd.DataFrame:
        gvp_dict = {item.get("requisite_code_egs", "").strip(): item for item in gvp_data}
        for idx, row in df_unique.iterrows():
            code = row["Код_Реквизита"]
            matched = gvp_dict.get(code)
            if matched:
                df_unique.at[idx, "Код_ГВП"] = matched.get("requisite_code_gvp", "—")
                df_unique.at[idx, "Наименование_ГВП"] = matched.get("field_name_gvp", "—")
                df_unique.at[idx, "Значения_ГВП"] = matched.get("mapped_values_gvp", "—")
                df_unique.at[idx, "Логика_Трансформации"] = matched.get("derivation_logic", "—")
        return df_unique

    def translate_tz_conditions(self, df_struct: pd.DataFrame, df_unique: pd.DataFrame) -> pd.DataFrame:
        """
        Заменяет реквизиты ЕГС на реквизиты ГВП в таблице структуры ТЗ.
        """
        mapping = {}
        for _, row in df_unique.iterrows():
            egs_code = str(row["Код_Реквизита"])
            gvp_code = str(row["Код_ГВП"])
            # Если нет аналога, оставляем пометку
            if gvp_code == "—" or "Отсутствует" in gvp_code:
                mapping[egs_code] = f"[НЕТ_АНАЛОГА_ГВП: {egs_code}]"
            else:
                mapping[egs_code] = gvp_code

        for idx, row in df_struct.iterrows():
            original_text = str(row["Исходный_текст_условия"])
            adapted_text = original_text
            
            # Поиск и замена всех кодов
            found_raw = self.req_pattern.findall(original_text)
            for raw_req in found_raw:
                clean_code = raw_req.strip()
                full_req_str = f"P[{clean_code}]"
                if full_req_str in mapping:
                    adapted_text = adapted_text.replace(full_req_str, mapping[full_req_str])
                    
            df_struct.at[idx, "Адаптированный_текст_ГВП"] = adapted_text

        return df_struct