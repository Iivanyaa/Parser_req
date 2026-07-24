import pandas as pd
from tz_engine import TZParserEngine
import sys

def test_engine():
    engine = TZParserEngine()
    
    df = pd.read_excel('Таблица логики.xlsx', sheet_name=0)
    col = df.columns[1] # assuming 2nd column is logic
    
    df_st, df_un, ast = engine.extract_requisites_from_column(df, col, include_ast=True)
    
    # Mocking Gemini data for testing translation
    mock_gvp = []
    for code in df_un["Код_Реквизита"]:
        mock_gvp.append({
            "requisite_code_egs": code,
            "requisite_code_gvp": f"GVP_{code}",
            "field_name_gvp": "Test",
            "mapped_values_gvp": "Test",
            "derivation_logic": "Test"
        })
    df_un = engine.merge_gvp_results(df_un, mock_gvp)
    df_st = engine.translate_tz_conditions(df_st, df_un)
    
    df_un.to_csv("test_unique.csv", encoding="utf-8")
    df_st.to_csv("test_struct.csv", encoding="utf-8")
    print("Done")
    
if __name__ == "__main__":
    test_engine()
