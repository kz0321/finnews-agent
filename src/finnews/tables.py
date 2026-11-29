"""Recognize financial statement headers and keep them with their original rows."""
import re

from .models import EvidenceSpan


STATEMENT = re.compile(
    r"statements? of (?:operations|income|cash flows?|financial position|profit or loss)|"
    r"income statements?|cash flow statements?|balance sheets?|收入表|損益表|损益表|現金流量表|现金流量表",
    re.I)
UNIT = re.compile(r"\b(?:millions?|billions?|thousands?|RMB|USD|CNY|HKD)\b|人民幣|人民币|百萬|百万", re.I)
PERIOD = re.compile(r"\b20\d{2}\b|\b(?:three|six|nine|twelve) months (?:ended|ending)\b|"
                    r"\b(?:quarter|year) ended\b|財年|财年|年度|季度", re.I)
METRIC = re.compile(r"net sales|revenues?|income|profit for|operating (?:profit|activities|cash)|"
                    r"cash flows?|cost of|gross (?:profit|margin)|property, plant|capex|营收|營收|收入|毛利|现金流|現金流",
                    re.I)


def cells(line):
    return [value.strip() for value in line.strip().strip("|").split("|")]


def core_metric(row):
    label = re.sub(r"\s*\(\d+\)\s*$", "", cells(row)[0].strip("* ")).lower()
    if re.fullmatch(r"(?:total )?(?:net sales|revenues?)", label):
        return "revenue"
    if re.fullmatch(r"net income|net profit|profit for the (?:period|year)", label):
        return "profit"
    if re.fullmatch(r"(?:net )?cash (?:flows? )?(?:generated (?:by|from)|provided by) operating activities", label):
        return "operating_cash_flow"
    return None


def signed_table_row(text):
    return re.sub(r"\(\s*(\d[\d,.]*)\s*\)(?=\s*\|)", r"-\1", text)


def _pipe(line):
    return line.strip().startswith("|") and line.strip().endswith("|")


def _separator(line):
    return _pipe(line) and all(re.fullmatch(r":?-{3,}:?", value) for value in cells(line))


def financial_table_rows(text):
    """Yield source offsets for table headers and individual substantive rows.

    A table needs period and unit information in the header or immediately
    preceding statement caption. Rows and headers remain separate exact spans.
    """
    lines = list(re.finditer(r"[^\n]+", text))
    for index, line in enumerate(lines):
        if index == 0 or not _separator(line[0]) or not _pipe(lines[index - 1][0]):
            continue
        columns = len(cells(line[0]))
        first = index - 1
        # Capture stacked column headers in the original table when present.
        while first > 0 and index - first < 4 and _pipe(lines[first - 1][0]):
            other = cells(lines[first - 1][0])
            if len(other) != columns or (other[0] and not UNIT.search(lines[first - 1][0])):
                break
            first -= 1
        # Also retain nearby statement caption/units without joining unrelated prose.
        for previous in range(first - 1, max(-1, first - 6), -1):
            earlier = lines[previous][0].strip()
            if _pipe(earlier) or len(earlier) > 180:
                break
            if STATEMENT.search(earlier) or UNIT.search(earlier) or PERIOD.search(earlier):
                first = previous
                continue
            if not re.fullmatch(r"[A-Za-z .,&'’()-]{1,45}", earlier):
                break
        header_end = index
        for following in range(index + 1, min(index + 5, len(lines))):
            row = lines[following][0]
            if not _pipe(row) or _separator(row) or cells(row)[0]:
                break
            header_end = following
        left, right = lines[first].start(), lines[header_end].end()
        header_text = text[left:right]
        if not UNIT.search(header_text) or not PERIOD.search(header_text):
            continue
        header = EvidenceSpan(start=left, end=right, text=header_text)
        for following in range(header_end + 1, len(lines)):
            row = lines[following]
            if not _pipe(row[0]) or _separator(row[0]):
                break
            if "\n\n" in text[lines[following - 1].end():row.start()]:
                break
            values = cells(row[0])
            if len(values) == columns and values[0] and any(re.search(r"\d", cell) for cell in values[1:]):
                yield header, row.start(), row.end()


def unit_qualified_amounts(header, row):
    """Pair a column's reported amount with the statement scale, without conversion."""
    label, *values = cells(row)
    if re.search(r"per share|per ADS|shares used|earnings per|%", label, re.I) or not METRIC.search(label):
        return []
    scales = {match.lower().rstrip("s") for match in re.findall(r"\b(millions?|thousands?|billions?)\b", header, re.I)}
    if len(scales) != 1:
        return []
    scale = next(iter(scales))
    qualified = []
    for cell in values:
        # A bare accounting parenthesis is a negative amount, not positive.
        cell = cell.strip(" *").replace(",", "").replace("$", "").replace(" ", "")
        if re.fullmatch(r"\(\d+(?:\.\d+)?\)", cell):
            cell = "-" + cell[1:-1]
        if re.fullmatch(r"-?\d+(?:\.\d+)?", cell):
            qualified.append(cell + " " + scale)
    return qualified


def _markdown_table(headers, rows):
    def line(columns):
        return "| " + " | ".join(value.replace("|", " ").strip() for value in columns) + " |"

    width = max(len(row) for row in (*headers, *rows))
    lines = [line([*row, *([""] * (width - len(row)))]) for row in headers]
    lines.append(line(["---"] * width))
    lines.extend(line([*row, *([""] * (width - len(row)))]) for row in rows)
    return "\n".join(lines)


def html_table_text(table):
    rows, first_data = [], None
    spanning = {}
    for index, node in enumerate(table.find_all("tr", limit=500)):
        columns = spanning.pop(index, {})
        position = 0
        for cell in node.find_all(["th", "td"], recursive=False):
            width = cell.get("colspan", "1")
            height = cell.get("rowspan", "1")
            width = max(1, min(20, int(width))) if str(width).isdigit() else 1
            height = max(1, min(20, int(height))) if str(height).isdigit() else 1
            while any(i in columns for i in range(position, position + width)):
                position += 1
            value = cell.get_text(" ", strip=True)
            for column in range(position, position + width):
                columns[column] = value if column == position or cell.name == "th" else ""
                for row in range(index + 1, index + height):
                    spanning.setdefault(row, {})[column] = columns[column]
            position += width
        if not columns:
            continue
        row = [columns.get(column, "") for column in range(max(columns) + 1)]
        if first_data is None and METRIC.search(row[0]) and any(re.search(r"\d", cell) for cell in row[1:]):
            first_data = len(rows)
        rows.append(row)
    if not first_data:
        return ""
    caption = table.find("caption", recursive=False)
    prefix = (caption.get_text(" ", strip=True) + "\n") if caption else ""
    headings = [" / ".join(dict.fromkeys(row[column] for row in rows[:first_data]
                                         if len(row) > column and row[column]))
                for column in range(max(map(len, rows)))]
    return prefix + _markdown_table([headings], rows[first_data:])


def pdf_table_text(layout):
    """Extract two aligned, explicitly dated RMB columns from a PDF page."""
    lines = [line.strip() for line in layout.splitlines() if line.strip()]
    amount = r"-?\(?\d[\d,]*(?:\.\d+)?\)?"
    row_pattern = re.compile(rf"(.+?) {{3,}}({amount}) {{3,}}({amount})")
    tables = []
    for index, line in enumerate(lines):
        years = re.fullmatch(r"(20\d{2}) {2,}(20\d{2})", line)
        if not years or index + 1 >= len(lines) or not re.search(r"RMB.{0,16}million", lines[index + 1], re.I):
            continue
        preceding = lines[max(0, index - 8):index]
        scope = next((item for item in reversed(preceding)
                      if re.match(r"^(?:three|six|nine|twelve) months ended\b|^year ended\b",
                                  item, re.I)), "")
        if not scope:
            continue
        # Quarter/year headings sometimes put the two identical month/day
        # labels on the line above their distinct years.
        date_row = re.fullmatch(r"(\d{1,2} [A-Za-z]+) {2,}(\d{1,2} [A-Za-z]+)", lines[index - 1])
        if date_row:
            column_titles = [f"{value} {year}" for value, year in zip(date_row.groups(), years.groups())]
        elif re.search(r"\b\d{1,2} [A-Za-z]+\b", scope):
            column_titles = list(years.groups())
        else:
            continue
        rows = []
        for candidate in lines[index + 2:index + 42]:
            matched = row_pattern.fullmatch(candidate)
            if not matched:
                if rows and not candidate.endswith(":"):
                    break
                continue
            label, current, prior = matched.groups()
            if len(label) > 115 or not re.search(r"[A-Za-z]", label):
                break
            rows.append([label, current, prior])
        if not any(METRIC.search(row[0]) for row in rows):
            continue
        statement = next((item for item in reversed(preceding)
                          if STATEMENT.search(item) or re.match(r"^Third Quarter of", item, re.I)), "")
        headings = [line for line in (statement, scope, lines[index + 1]) if line]
        tables.append("\n".join(headings) + "\n" + _markdown_table([["Item", *column_titles]], rows))
    return "\n\n".join(tables)
