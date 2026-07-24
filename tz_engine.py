from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional
import re

import pandas as pd


@dataclass
class Token:
    type: str
    value: str


@dataclass
class ASTNode:
    kind: str = "NODE"


@dataclass
class RequisiteNode(ASTNode):
    code: str = ""
    kind: str = "REQUISITE"


@dataclass
class PredicateNode(ASTNode):
    left: RequisiteNode = None
    operator: str = ""
    right: Any = None
    kind: str = "PREDICATE"


@dataclass
class BinaryNode(ASTNode):
    operator: str = ""
    left: ASTNode = None
    right: ASTNode = None
    kind: str = "BINARY"


@dataclass
class UnaryNode(ASTNode):
    operator: str = ""
    child: ASTNode = None
    kind: str = "UNARY"


class TZParserEngine:
    """
    Движок для извлечения реквизитов, мержа данных и адаптации ТЗ.
    """

    def __init__(self):
        self.req_pattern = re.compile(r"[PРpр]\[(.*?)\]", re.IGNORECASE)
        self.dict_pattern = re.compile(r"справочник[у]?\s*(\d+)", re.IGNORECASE)

    def parse_formula(self, text: str) -> Optional[ASTNode]:
        tokens = self._tokenize(text)
        if not tokens:
            return None
        parser = _RecursiveParser(tokens)
        return parser.parse()

    def _tokenize(self, text: str) -> List[Token]:
        tokens: List[Token] = []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if text[i:i + 2] in {"<=", ">=", "<>"}:
                tokens.append(Token("OP", text[i:i + 2]))
                i += 2
                continue
            if ch in "(),":
                tokens.append(Token(ch, ch))
                i += 1
                continue
            if ch in "=<>#":
                tokens.append(Token("OP", ch))
                i += 1
                continue
            if ch.lower() in ("p", "р") and i + 1 < len(text) and text[i + 1] == "[":
                end = text.find("]", i + 2)
                if end != -1:
                    code = text[i + 2:end]
                    tokens.append(Token("REQUISITE", f"P[{code}]"))
                    i = end + 1
                    continue
            if text[i:i + 3].upper() == "AND":
                tokens.append(Token("AND", "AND"))
                i += 3
                continue
            if text[i:i + 2].upper() == "OR":
                tokens.append(Token("OR", "OR"))
                i += 2
                continue
            if text[i:i + 3].upper() == "NOT":
                tokens.append(Token("NOT", "NOT"))
                i += 3
                continue
            if text[i:i + 2].upper() == "IN":
                tokens.append(Token("IN", "IN"))
                i += 2
                continue
            if text[i:i + 7].upper() == "BETWEEN":
                tokens.append(Token("BETWEEN", "BETWEEN"))
                i += 7
                continue
            start = i
            while i < len(text) and not text[i].isspace() and text[i] not in "(),=<>#":
                i += 1
            value = text[start:i]
            if value:
                tokens.append(Token("VALUE", value))
            continue
        return tokens

    def extract_requisites_from_column(self, df: pd.DataFrame, column_name: str, include_ast: bool = False):
        structured_data = []
        requisite_usage_count: dict[str, int] = {}
        ast_index = {}

        for idx, cell_value in enumerate(df[column_name]):
            text = str(cell_value).strip()
            if not text or text.lower() == "nan":
                continue

            structure = {
                "Индекс_строки": idx + 1,
                "Исходный_текст_условия": text,
                "Найденные_реквизиты_ЕГС": "",
                "Адаптированный_текст_ГВП": "Ожидает генерации..."
            }

            try:
                ast = self.parse_formula(text)
            except Exception:
                ast = None
            ast_index[idx + 1] = ast
            requisites_in_row = self._collect_requisites_from_ast(ast)
            if not requisites_in_row:
                requisites_in_row = self._collect_requisites_from_text(text)
            if requisites_in_row:
                structure["Найденные_реквизиты_ЕГС"] = ", ".join(requisites_in_row)
                for req_code in requisites_in_row:
                    requisite_usage_count[req_code] = requisite_usage_count.get(req_code, 0) + 1

            if requisites_in_row:
                structured_data.append(structure)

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

        structured_df = pd.DataFrame(structured_data)
        unique_df = pd.DataFrame(unique_reqs_list)
        if include_ast:
            return structured_df, unique_df, ast_index
        return structured_df, unique_df

    def _collect_requisites_from_text(self, text: str) -> List[str]:
        found = []
        for match in self.req_pattern.finditer(text):
            code = f"P[{match.group(1).strip()}]"
            if code not in found:
                found.append(code)
        return found

    def _collect_requisites_from_ast(self, node: Optional[ASTNode]) -> List[str]:
        if node is None:
            return []
        if isinstance(node, RequisiteNode):
            return [node.code]
        if isinstance(node, BinaryNode):
            return self._collect_requisites_from_ast(node.left) + self._collect_requisites_from_ast(node.right)
        if isinstance(node, UnaryNode):
            return self._collect_requisites_from_ast(node.child)
        if isinstance(node, PredicateNode):
            return self._collect_requisites_from_ast(node.left)
        return []

    def merge_egs_results(self, df_unique: pd.DataFrame, gemini_data: list) -> pd.DataFrame:
        gemini_dict = {str(item.get("requisite_code", "")).strip(): item for item in gemini_data}
        for idx, row in df_unique.iterrows():
            code = str(row["Код_Реквизита"])
            matched = gemini_dict.get(code)
            if not matched:
                clean_code = str(row["Чистый_Код"])
                for g_key, g_val in gemini_dict.items():
                    if clean_code in g_key:
                        matched = g_val
                        break
            if matched:
                df_unique.at[idx, "Наименование_ЕГС"] = matched.get("field_name", "Не указано")
                df_unique.at[idx, "Значения_ЕГС"] = matched.get("allowed_values_or_dict", "—")
        return df_unique

    def merge_gemini_results(self, df_unique: pd.DataFrame, gemini_data: list) -> pd.DataFrame:
        return self.merge_egs_results(df_unique, gemini_data)

    def merge_gvp_results(self, df_unique: pd.DataFrame, gvp_data: list) -> pd.DataFrame:
        gvp_dict = {str(item.get("requisite_code_egs", "")).strip(): item for item in gvp_data}
        for idx, row in df_unique.iterrows():
            code = str(row["Код_Реквизита"])
            matched = gvp_dict.get(code)
            if matched:
                df_unique.at[idx, "Код_ГВП"] = matched.get("requisite_code_gvp", "—")
                df_unique.at[idx, "Наименование_ГВП"] = matched.get("field_name_gvp", "—")
                df_unique.at[idx, "Значения_ГВП"] = matched.get("mapped_values_gvp", "—")
                df_unique.at[idx, "Логика_Трансформации"] = matched.get("derivation_logic", "—")
        return df_unique

    def translate_tz_conditions(self, df_struct: pd.DataFrame, df_unique: pd.DataFrame, llm_extractor=None) -> pd.DataFrame:
        mapping = {}
        for _, row in df_unique.iterrows():
            egs_code = str(row["Код_Реквизита"])
            gvp_code = str(row["Код_ГВП"])
            values_map = row.get("Значения_ГВП", {})
            if isinstance(values_map, str) and values_map in {"—", ""}:
                values_map = {}
            
            if gvp_code in {"—", "", "Не найдено", "Отсутствует", "Ошибка API"} or "Отсутствует" in gvp_code:
                mapping[egs_code] = {"code": f"[НЕТ_АНАЛОГА_ГВП: {egs_code}]", "values_mapping": values_map}
            else:
                mapping[egs_code] = {"code": gvp_code, "values_mapping": values_map}

        for idx, row in df_struct.iterrows():
            original_text = str(row["Исходный_текст_условия"])
            if llm_extractor:
                adapted_text = llm_extractor.translate_formula_with_llm(original_text, mapping)
            else:
                # Fallback to simple string replacement
                flat_mapping = {k: v["code"] for k, v in mapping.items()}
                adapted_text = self._translate_formula_text(original_text, flat_mapping)
            
            df_struct.at[idx, "Адаптированный_текст_ГВП"] = adapted_text

        return df_struct

    def _translate_formula_text(self, text: str, mapping: dict[str, str]) -> str:
        tokens = self._tokenize(text)
        result = []
        for token in tokens:
            if token.type == "REQUISITE":
                result.append(mapping.get(token.value, token.value))
            else:
                result.append(token.value)
        return " ".join(result).strip()


class _RecursiveParser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.current = 0

    def parse(self) -> Optional[ASTNode]:
        node = self._parse_or()
        if self.current < len(self.tokens):
            return node
        return node

    def _parse_or(self) -> ASTNode:
        node = self._parse_and()
        while self._match("OR"):
            node = BinaryNode(kind="BINARY", operator="OR", left=node, right=self._parse_and())
        return node

    def _parse_and(self) -> ASTNode:
        node = self._parse_not()
        while self._match("AND"):
            node = BinaryNode(kind="BINARY", operator="AND", left=node, right=self._parse_not())
        return node

    def _parse_not(self) -> ASTNode:
        if self._match("NOT"):
            return UnaryNode(kind="UNARY", operator="NOT", child=self._parse_not())
        return self._parse_primary()

    def _parse_primary(self) -> ASTNode:
        if self._match("("):
            node = self._parse_or()
            self._consume(")")
            return node
        if self._peek().type == "REQUISITE":
            left = RequisiteNode(kind="REQUISITE", code=self._advance().value)
            if self._match("OP"):
                op = self._previous().value
                right = self._parse_value()
                return PredicateNode(kind="PREDICATE", left=left, operator=op, right=right)
            if self._match("IN"):
                self._consume("(")
                values = [self._parse_value()]
                while self._match(","):
                    values.append(self._parse_value())
                self._consume(")")
                return PredicateNode(kind="PREDICATE", left=left, operator="IN", right=values)
            if self._match("BETWEEN"):
                left_value = self._parse_value()
                self._consume("AND")
                right_value = self._parse_value()
                return PredicateNode(kind="PREDICATE", left=left, operator="BETWEEN", right=(left_value, right_value))
            return PredicateNode(kind="PREDICATE", left=left, operator="IS_PRESENT", right=None)
        raise ValueError("Не удалось разобрать формулу")

    def _parse_value(self):
        tok = self._advance()
        if tok.type == "VALUE":
            return tok.value
        if tok.type == "REQUISITE":
            return tok.value
        if tok.type == "(":
            values = [self._parse_value()]
            while self._match(","):
                values.append(self._parse_value())
            self._consume(")")
            return values
        return tok.value

    def _match(self, token_type: str) -> bool:
        if self.current < len(self.tokens) and self.tokens[self.current].type == token_type:
            self.current += 1
            return True
        return False

    def _peek(self) -> Token:
        return self.tokens[self.current]

    def _advance(self) -> Token:
        tok = self.tokens[self.current]
        self.current += 1
        return tok

    def _previous(self) -> Token:
        return self.tokens[self.current - 1]

    def _consume(self, token_type: str) -> Token:
        if self.current >= len(self.tokens) or self.tokens[self.current].type != token_type:
            raise ValueError(f"Ожидался {token_type}, получен {self.tokens[self.current].type if self.current < len(self.tokens) else 'EOF'}")
        return self._advance()