from ragrag.report_scope import ReportScope, normalize_query, source_aliases


def test_aliases_require_identity_evidence_and_exclude_subsidiaries():
    metadata = {"company_full": "上海示例股份有限公司", "stock_code": "600001"}
    page = {"page": 1, "page_id": "600001-2021:1", "rows": [
        {"type": "text", "text": "公司代码：600001 公司简称：示例旧名"},
        {"type": "excel", "text": "公司的中文简称 | 示例新名"},
        {"type": "excel", "text": "公司、本公司、母公司、公司或本公司、示例文具 | 指 | 上海示例股份有限公司"},
        {"type": "excel", "text": "示例子公司 | 指 | 上海示例子公司有限公司"},
        {"type": "excel", "text": "股票种类 | 股票简称 | 股票代码 | 变更前股票简称"},
        {"type": "excel", "text": "A股 | 示例股票 | 600001 | 示例曾用名"},
        {"type": "excel", "text": "公司名称 | 营业收入 | 净利润"},
        {"type": "excel", "text": "股票简称 | 最初投资金额（元） | 期末余额"},
        {"type": "excel", "text": "合作方 | 指 | 合作方股份公司（股票简称：合作方，股票代码：600999）"},
    ]}
    aliases = source_aliases([page], metadata)
    assert {row["alias"] for row in aliases} == {"示例旧名", "示例新名", "示例文具", "示例股票", "示例曾用名"}
    assert all(row["raw_text"] == page["rows"][row["row_index"]]["text"] for row in aliases)


def test_explicit_subject_and_collision_fail_closed():
    reports = {
        "600001-2021": {"company": "甲公司", "company_full": "甲公司股份有限公司",
                        "stock_code": "600001", "year": "2021"},
        "600002-2021": {"company": "乙公司", "company_full": "乙公司股份有限公司",
                        "stock_code": "600002", "year": "2021"},
    }
    scope = ReportScope(reports, {"600001-2021": [{"alias": "甲旧名"}, {"alias": "共用名"}],
                                 "600002-2021": [{"alias": "共用名"}, {"alias": "母公司"}]})
    assert scope.resolve("甲旧名2021年收入")["report_id"] == "600001-2021"
    assert scope.resolve("600001 2021年收入")["report_id"] == "600001-2021"
    assert scope.resolve("600001 2021年归属于母公司的净利润")["report_id"] == "600001-2021"
    assert scope.resolve("甲公司：2021年与乙公司的合作关系")["report_id"] == "600001-2021"
    assert not scope.resolve("甲公司和乙公司2021年收入")["report_id"]
    assert not scope.resolve("甲公司：比较2021年甲公司和乙公司收入")["report_id"]
    assert not scope.resolve("共用名2021年收入")["report_id"]
    assert not scope.resolve("编号16000012在2021年收入")["report_id"]
    assert not scope.resolve("甲公司2020年与2021年收入")["report_id"]
    assert scope.resolve("甲公司2021年年报PDF第10页，2021年金额减2020年金额")["report_id"] == "600001-2021"
    assert scope.resolve("甲公司2021年度报告列示的2020年收入")["report_id"] == "600001-2021"
    assert not scope.resolve("比较甲公司2020与2021年年报收入")["report_id"]
    assert not scope.resolve("甲公司2021年年报与2020年年报收入")["report_id"]
    assert scope.resolve("甲公司2021年年报PDF第10页，表格“乙公司项目补助”的金额")["report_id"] == "600001-2021"
    assert not scope.resolve("甲公司和乙公司2021年年报PDF第10页的金额")["report_id"]
    assert not scope.resolve("甲公司2021年年报和乙公司2021年年报的金额")["report_id"]


def test_combined_a_and_h_share_cover_labels_do_not_become_part_of_the_name():
    metadata = {"company_full": "上海医药集团股份有限公司", "stock_code": "601607"}
    page = {"page": 1, "page_id": "601607-2020:1", "rows": [{"type": "text", "text":
        "公司A股代码：601607公司简称：上海医药公司H股代码：02607公司简称：上海醫藥债券代码：155006"}]}
    assert {row["alias"] for row in source_aliases([page], metadata)} == {"上海医药", "上海醫藥"}


def test_short_self_definition_does_not_match_an_industry_word():
    reports = {
        "601668-2021": {"company": "中国建筑", "company_full": "中国建筑股份有限公司",
                        "stock_code": "601668", "year": "2021"},
        "600515-2021": {"company": "海航基础", "company_full": "海航基础设施投资集团股份有限公司",
                        "stock_code": "600515", "year": "2021"},
    }
    scope = ReportScope(reports, {"600515-2021": [{"alias": "基础"}]})
    assert scope.resolve("中国建筑：2021年房屋建筑和基础设施业务分别是多少")["report_id"] == "601668-2021"
    assert scope.resolve("海航基础2021年收入")["report_id"] == "600515-2021"
    assert not scope.resolve("基础2021年收入")["report_id"]


def test_missing_year_of_second_company_cannot_turn_comparison_into_single_company():
    reports = {
        "600001-2020": {"company": "甲公司", "company_full": "甲股份有限公司",
                        "stock_code": "600001", "year": "2020"},
        "600002-2021": {"company": "乙公司", "company_full": "乙股份有限公司",
                        "stock_code": "600002", "year": "2021"},
    }
    scope = ReportScope(reports)
    assert not scope.resolve("甲公司和乙公司2020年年报的营业收入分别是多少")["report_id"]
    assert not scope.resolve("甲公司2020年年报与乙公司相比收入如何")["report_id"]
    assert scope.resolve("甲公司2020年年报，表格‘乙公司补助’金额")["report_id"] == "600001-2020"
    assert scope.resolve("甲公司２０２０年收入")["report_id"] == "600001-2020"
    assert scope.resolve("甲\u200b公\u200b司2020年收入")["report_id"] == "600001-2020"


def test_query_format_cleanup_preserves_financial_signs_and_values():
    assert normalize_query("２０２１年－１，００１．２５％与(2.50)和−3.6") == "2021年-1,001.25%与(2.50)和−3.6"
