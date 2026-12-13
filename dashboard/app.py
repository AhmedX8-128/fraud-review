import hashlib
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API = os.getenv("FRAUD_API_URL", "http://127.0.0.1:8112").rstrip("/")
STATS = json.loads((ROOT / "docs/benchmark.json").read_text())
NAMES = {"xgboost": "XGBoost", "isolation": "Isolation Forest"}
st.set_page_config(page_title="Fraud Review · V3", layout="wide")
st.markdown(
    """
<style>
[data-testid="stMainBlockContainer"]{max-width:1240px;padding:2.8rem 2rem}
header[data-testid="stHeader"]{background:transparent;height:2rem}
.brand{color:#143854;font-weight:770;font-size:19px;letter-spacing:-.4px;direction:ltr;text-align:left}
.brand b{display:inline-block;padding:3px 9px;border-radius:8px;color:white;background:#463db5;margin-right:10px}
.brand small{font-size:12px;letter-spacing:1px;color:#6759ca;margin-left:7px}
[data-testid="stMetric"]{background:white;border:1px solid #dee4ef;padding:12px 18px;border-radius:13px}
[data-testid="stMetricValue"]{font-size:1.8rem;font-weight:650}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
h1{font-size:1.95rem!important;letter-spacing:-.6px}
h3{font-size:1.15rem!important}
.bar{display:grid;direction:ltr;align-items:center;grid-template-columns:66px 1fr 62px;gap:8px;margin:10px 0;font-size:14px}
.track{background:linear-gradient(to right,#f1f4fa 49.6%,#a9b2c5 49.6% 50.4%,#f1f4fa 50.4%);height:15px;border-radius:3px;position:relative}
.track i{display:block;position:absolute;height:100%;border-radius:3px}
@media(max-width:650px){[data-testid="stMainBlockContainer"]{padding:2.7rem 1rem}}
</style>
""",
    unsafe_allow_html=True,
)
brand, switch = st.columns([4, 1])
brand.markdown(
    '<div class="brand"><b>FR</b>Fraud Review <small>V3</small></div>',
    unsafe_allow_html=True,
)
ar = (
    switch.segmented_control(
        "Language",
        ["EN", "عربي"],
        default="EN",
        label_visibility="collapsed",
        required=True,
    )
    == "عربي"
)
if ar:
    st.markdown(
        """<style>[data-testid=stMarkdownContainer],h1,h2,h3,[data-testid=stCaptionContainer]{direction:rtl;text-align:right;letter-spacing:normal!important}</style>""",
        unsafe_allow_html=True,
    )


def t(en, arabic):
    return arabic if ar else en


def metrics(items):
    for c, (label, v) in zip(st.columns(len(items)), items):
        c.metric(label, v)


def explanation(exp):
    st.subheader(t("Why this row?", "لماذا رُشّح هذا الصف؟"))
    st.caption(
        t(
            "TreeSHAP · Top five contributions to the raw model score",
            "TreeSHAP · أكبر خمسة تأثيرات على درجة النموذج الخام",
        )
    )
    width = max(abs(r["effect"]) for r in exp["factors"]) or 1
    for factor in exp["factors"]:
        value = factor["effect"]
        color, anchor = ("#5650c9", "left") if value >= 0 else ("#118478", "right")
        st.markdown(
            f'<div class="bar"><b>{factor["feature"]}</b><div class="track"><i style="{anchor}:50%;width:{abs(value) / width * 50:.2f}%;background:{color}"></i></div><span>{value:+.3f}</span></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        t(
            "Purple raises the score. Green lowers it. V1–V28 are anonymized features, so their business meanings are unknown.",
            "البنفسجي يرفع الدرجة والأخضر يخفضها. الخصائص من V1 إلى V28 مجهّلة ومعانيها الأصلية غير متاحة.",
        )
    )
    with st.expander(t("Score calculation", "طريقة الحساب")):
        st.write(
            t(
                "Base, remaining factors and total in log-odds",
                "الأساس وباقي التأثيرات والإجمالي بوحدة لوغاريتم الأرجحية",
            )
        )
        st.code(
            f"Base: {exp['base']:+.4f}\nOther 24: {exp['other']:+.4f}\nTotal margin: {exp['margin']:+.4f}"
        )


def review():
    st.title(t("Transaction review queue", "قائمة مراجعة المعاملات"))
    st.caption(
        t(
            "Rank transactions for manual review. Scores are model outputs, not calibrated probabilities.",
            "رتّب المعاملات للفحص اليدوي. الدرجة ناتج النموذج ولا تمثل احتمالًا مُعايرًا للاحتيال.",
        )
    )
    with st.container(border=True):
        a, b, c, d = st.columns([1.3, 1.2, 1.15, 1])
        source = a.selectbox(
            t("Input", "المصدر"),
            [t("Synthetic demo", "مثال اصطناعي"), t("Upload CSV", "رفع CSV")],
        )
        demo = source in ("Synthetic demo", "مثال اصطناعي")
        name = b.selectbox(t("Model", "النموذج"), list(NAMES.values()))
        method = "xgboost" if name == "XGBoost" else "isolation"
        mode = c.selectbox(
            t("Review budget", "حجم المراجعة"),
            [t("Percentage", "نسبة مئوية"), t("Row limit", "عدد الصفوف")],
        )
        params = {"method": method, "explain_top": 25}
        if mode in ("Percentage", "نسبة مئوية"):
            rate = d.number_input(
                t("Batch share (%)", "نسبة الدفعة (%)"),
                0.01,
                10.0,
                2.0,
                step=0.1,
                format="%.2f",
            )
            params["bps"] = round(rate * 100)
        else:
            params["limit"] = d.number_input(
                t("Maximum rows", "أقصى عدد"), 1, 10000, 20
            )
        if demo:
            data = (ROOT / "examples/transactions.csv").read_bytes()
        else:
            st.caption(
                t(
                    "Anonymized UTF-8 CSV · V1–V28 and Amount · max 32 MiB / 100,000 rows. Do not submit personal or card information.",
                    "ملف CSV مجهّل يشمل V1 إلى V28 وAmount بحد 32 ميبيبايت و100 ألف صف. لا ترفع بيانات شخصية أو أرقام بطاقات.",
                )
            )
            f = st.file_uploader("CSV", type="csv", label_visibility="collapsed")
            data = f.getvalue() if f is not None else None
        if st.checkbox(
            t("Set a minimum score", "تطبيق حد أدنى للدرجة يشمل القيمة المحددة")
        ):
            params["minimum"] = st.slider(
                t("Minimum score", "الحد الأدنى"), 0.0, 1.0, 0.5, 0.01
            )
            st.caption(
                t(
                    "The two models use different score scales. Choose the minimum separately for each model.",
                    "تختلف درجات النموذجين. اضبط الحد لكل نموذج على حدة.",
                )
            )
        run = st.button(
            t("Rank transactions", "ترتيب المعاملات"),
            type="primary",
            disabled=data is None,
        )
    if data is None:
        return
    key = (hashlib.sha256(data).hexdigest(), tuple(sorted(params.items())))
    cached, result = st.session_state.get("batch", (None, None))
    if run or (demo and cached != key):
        st.session_state.pop("batch", None)
        try:
            response = requests.post(
                API + "/v3/review",
                params=params,
                files={"file": ("batch.csv", data, "text/csv")},
                timeout=90,
            )
            if response.status_code in (400, 413, 422):
                st.error(response.json()["detail"])
                return
            response.raise_for_status()
            result = response.json()
            st.session_state.batch = (key, result)
        except requests.RequestException:
            st.error(
                t(
                    "Check that the API is running, then retry.",
                    "تأكد من تشغيل خدمة التحليل ثم أعد المحاولة.",
                )
            )
            return
    elif cached != key:
        st.info(
            t(
                "Run the analysis to update this queue.",
                "اضغط ترتيب المعاملات لتحديث النتائج.",
            )
        )
        return
    n, k = result["input_rows"], result["review_rows"]
    metrics(
        [
            (t("Transactions", "المعاملات"), f"{n:,}"),
            (t("Review queue", "للمراجعة"), f"{k:,}"),
            (t("Priority 1", "الأولوية الأولى"), (k + 1) // 2),
            (t("Reviewed share", "نسبة المراجعة"), f"{k / n:.2%}"),
        ]
    )
    if not k:
        st.info(
            t(
                "No rows selected. Increase the budget, use a row limit or adjust the minimum score.",
                "لا توجد صفوف مختارة. ارفع النسبة، أو حدد عددًا، أو اخفض الحد الأدنى.",
            )
        )
        return
    frame = pd.DataFrame(result["alerts"])[["source_row", "score", "priority"]]
    left, right = st.columns([1.18, 1], gap="large")
    with left:
        st.subheader(t("Ranked transactions", "المعاملات المرتبة"))
        st.dataframe(
            frame,
            hide_index=True,
            height=280,
            width="stretch",
            column_config={
                "source_row": t("Source row", "رقم الصف"),
                "priority": t("Priority", "الأولوية"),
                "score": st.column_config.ProgressColumn(
                    t("Score", "الدرجة"), min_value=0, max_value=1, format="%.5f"
                ),
            },
        )
        st.download_button(
            t("Export queue · CSV", "تنزيل القائمة CSV"),
            frame.to_csv(index=False),
            f"{method}-queue.csv",
            "text/csv",
        )
        st.caption(
            t(
                "Row 1 follows the header. Only the row number, score and priority are exported.",
                "يبدأ الترقيم بعد العنوان. يشمل التصدير رقم الصف والدرجة والأولوية فقط.",
            )
        )
    with right:
        if method == "xgboost":
            options = {
                r["source_row"]: r["explanation"]
                for r in result["alerts"]
                if "explanation" in r
            }
            selected = st.selectbox(
                t("Explain a source row · first 25", "تفسير أحد أول 25 صفًا مرشحًا"),
                list(options),
            )
            explanation(options[selected])
        else:
            st.subheader(t("Anomaly scores by rank", "درجات الشذوذ حسب الترتيب"))
            chart = frame.head(50).copy()
            chart.index += 1
            st.bar_chart(chart, y="score", height=235, color="#5751c6")
            st.caption(
                t(
                    "Higher scores mean more unusual transactions. Switch to XGBoost for TreeSHAP.",
                    "كلما زادت الدرجة زاد الشذوذ. اختر XGBoost لتفسير الخصائص.",
                )
            )


def benchmark():
    st.title(t("Model comparison", "مقارنة النموذجين"))
    st.caption(
        t(
            "Historical test period · 42,724 transactions · 52 labeled frauds · Previously reviewed during development. Independent of your uploaded batch.",
            "فترة اختبار تاريخية سبق فحصها خلال التطوير. تضم 42,724 معاملة و52 حالة احتيال. الأرقام مستقلة عن الملف المرفوع.",
        )
    )
    stats = STATS["models"]
    budgets = [r["bps"] for r in stats["xgboost"]["budgets"]]
    budget = st.select_slider(
        t("Review share", "نسبة المراجعة"),
        budgets,
        value=200,
        format_func=lambda v: f"{v / 100:g}%",
    )
    results = {k: v["budgets"][budgets.index(budget)] for k, v in stats.items()}
    x, i = results["xgboost"], results["isolation"]
    metrics(
        [
            (t("Rows per model", "المراجعات لكل نموذج"), x["reviewed"]),
            ("XGBoost · " + t("hits", "المكتشف"), x["hits"]),
            ("Isolation Forest · " + t("hits", "المكتشف"), i["hits"]),
            (t("Additional hits", "فرق المكتشف"), f"{x['hits'] - i['hits']:+}"),
        ]
    )
    table = []
    for k, r in results.items():
        table.append(
            {
                t("Model", "النموذج"): NAMES[k],
                t("False alerts", "الإنذارات الكاذبة"): r["false_alerts"],
                t("Missed", "الفائت"): r["missed"],
                "Precision": f"{r['precision']:.2%}",
                "Recall": f"{r['recall']:.2%}",
                "AP": f"{stats[k]['ap']:.4f}",
                "PR-AUC": f"{stats[k]['pr_auc']:.4f}",
            }
        )
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander(t("Compare all review budgets", "مقارنة كل نسب المراجعة")):
        detail = pd.DataFrame(
            [
                dict(model=NAMES[k], review_pct=row["bps"] / 100, **row)
                for k, v in stats.items()
                for row in v["budgets"]
            ]
        ).drop(columns="bps")
        st.dataframe(detail, hide_index=True, width="stretch")
        st.download_button(
            t("Export comparison · CSV", "تحميل المقارنة CSV"),
            detail.to_csv(index=False),
            "benchmarks.csv",
            "text/csv",
        )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader(t("Precision vs. recall", "الدقة الإيجابية والاستدعاء"))
        points = pd.DataFrame(
            [
                (NAMES[k], r, p, j)
                for k, v in stats.items()
                for j, (r, p) in enumerate(v["curve"])
            ],
            columns=["Model", "Recall", "Precision", "Order"],
        )
        chart = (
            alt.Chart(points)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X(
                    "Recall:Q",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y=alt.Y(
                    "Precision:Q",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=list(NAMES.values()), range=["#5547be", "#008677"]
                    ),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                order="Order:Q",
                tooltip=["Model", "Precision", "Recall"],
            )
        )
        st.altair_chart(chart.properties(height=250), width="stretch")
        st.caption(
            t(
                "AP and trapezoidal PR-AUC summarize the full ranking. The table's precision and recall use the selected budget.",
                "تلخّص AP وPR-AUC الترتيب الكامل. تعتمد الدقة والاستدعاء في الجدول على النسبة المحددة.",
            )
        )
    with right:
        st.subheader(t("Cost scenario", "تقدير التكلفة"))
        fee = st.number_input(
            t("Review cost per row", "تكلفة فحص المعاملة"), 0.0, 100000.0, 1.0, 0.5
        )
        recovery = st.slider(
            t("Assumed preventable share", "النسبة المفترض منع خسارتها"), 0, 100, 50, 5
        )
        rows = []
        for key, r in results.items():
            flagged = r["flagged_amount"]
            rows.append(
                {
                    t("Model", "النموذج"): NAMES[key],
                    t("Flagged fraud value", "قيمة الاحتيال المرصود"): round(
                        flagged, 2
                    ),
                    t("Estimated net", "الصافي التقديري"): round(
                        flagged * recovery / 100 - fee * r["reviewed"], 2
                    ),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            t(
                "Estimated net = flagged fraud value × assumed prevention rate − all review costs. Use the dataset's currency. Real savings were not measured.",
                "الصافي التقديري = قيمة الاحتيال المرصود × النسبة المفترضة − تكلفة جميع المراجعات. استخدم عملة البيانات. لم تُقَس وفورات حقيقية.",
            )
        )


view = st.segmented_control(
    "View",
    ["review", "benchmark"],
    format_func=lambda k: (
        t("Review", "المراجعة")
        if k == "review"
        else t("Model comparison", "مقارنة النماذج")
    ),
    key="section_tab",
    default="review",
    required=True,
    label_visibility="collapsed",
)
if view == "review":
    review()
else:
    benchmark()
