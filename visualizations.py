import os
import altair as alt
import pandas as pd


# ==================== Data Preparation ====================

alt.data_transformers.disable_max_rows()

# Run this script from the project folder (the one with index.html).
# Charts are saved to the charts folder.
os.makedirs("charts", exist_ok=True)

df = pd.read_csv("data/ai_student_impact_cleaned_sample_8000_dataset.csv")

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())


# ==================== Shared Helpers ====================

# Injected into every exported chart so the Altair dropdowns match the
# website font and the chart sits flush inside its iframe.
EMBED_STYLE = """<style>
  body { margin: 0; font-family: Arial, Helvetica, sans-serif; overflow-x: auto; }
  #vis.vega-embed { width: fit-content; margin: 0 auto; }
  .vega-bindings { margin-top: 6px; }
  .vega-bindings, .vega-bindings label, .vega-bindings select,
  .vega-bindings span {
    font-family: Arial, Helvetica, sans-serif;
    font-size: 13px;
    color: #333333;
  }
</style>"""


def save_chart(chart, name):
    """Save a chart to charts/<name>.html and inject the shared style."""
    path = f"charts/{name}.html"
    chart.save(path, embed_options={"actions": False})

    with open(path, encoding="utf-8") as f:
        html = f.read()

    html = html.replace("</head>", EMBED_STYLE + "\n</head>", 1)

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# ==================== Color Scheme ====================

blue = "#4C78A8"
orange = "#E69545"
green = "#72A59B"
red = "#C66B68"


# Order of AI usage categories

band_order = [
    "Minimal",
    "Moderate",
    "High",
    "Very High"
]


# ==========================================================
# Visualization 1
# Understanding AI Adoption Across Majors
# ==========================================================


# Calculate mean, median, and count

major_summary = df.groupby(
    "Major_Category"
)["Weekly_GenAI_Hours"].agg(
    ["mean", "median", "count"]
).reset_index()

major_summary["mean"] = major_summary["mean"].round(2)
major_summary["median"] = major_summary["median"].round(2)

# Extra findings used in the narrative are also available in the hover tooltip.
stem_reference = df.loc[df["Major_Category"] == "STEM", "Weekly_GenAI_Hours"].median()
major_extra = df.groupby("Major_Category")["Weekly_GenAI_Hours"].agg(
    Very_High_Share=lambda x: (x > 15).mean(),
    Above_STEM_Median=lambda x: (x > stem_reference).mean()
).reset_index()
major_summary = major_summary.merge(major_extra, on="Major_Category")

print("\nAI Usage Across Majors:")
print(major_summary)


# Sort majors by average AI usage

major_order = major_summary.sort_values(
    "mean",
    ascending=False
)["Major_Category"].tolist()


# Base chart

base = alt.Chart(major_summary).encode(

    y=alt.Y(
        "Major_Category:N",
        sort=major_order,
        title="Academic Major"
    ),

    tooltip=[
        alt.Tooltip("Major_Category:N", title="Major"),
        alt.Tooltip("mean:Q", title="Mean AI Hours", format=".2f"),
        alt.Tooltip("median:Q", title="Median AI Hours", format=".2f"),
        alt.Tooltip("count:Q", title="Number of Records"),
        alt.Tooltip("Very_High_Share:Q", title="Using AI >15 hours/week", format=".1%"),
        alt.Tooltip("Above_STEM_Median:Q", title=f"Above STEM median ({stem_reference:.2f} h)", format=".1%")
    ]

)


# Mean bars

mean_bars = base.mark_bar(
    color=blue,
    size=32
).encode(

    x=alt.X(
        "mean:Q",
        title="Weekly GenAI Hours",
        scale=alt.Scale(domain=[0, 12])
    )

)


# Median markers

median_lines = base.mark_tick(
    color=orange,
    orient="vertical",
    thickness=4,
    size=40
).encode(

    x="median:Q"

)


# Mean labels

mean_labels = base.mark_text(
    align="left",
    baseline="middle",
    dx=6,
    fontSize=12,
    color=blue
).encode(

    x="mean:Q",
    text=alt.Text("mean:Q", format=".2f")

)


# Median labels

median_labels = base.mark_text(
    align="right",
    baseline="middle",
    dx=-7,
    fontSize=12,
    color="white",
    fontWeight="bold"
).encode(

    x="median:Q",
    text=alt.Text("median:Q", format=".2f")

)


# Combine the layers

chart1 = (
    mean_bars
    + median_lines
    + mean_labels
    + median_labels
).properties(

    title=alt.TitleParams(
        text="Weekly GenAI Usage by Academic Major",
        subtitle="Blue bars: Mean | Orange markers: Median",
        anchor="middle"
    ),

    width=480,
    height=300

).configure_axis(

    labelFontSize=12,
    titleFontSize=13

).configure_title(

    fontSize=15,
    subtitleFontSize=12

)

save_chart(chart1, "chart1")


# ==========================================================
# Visualization 2
# Does More AI Mean Better Grades?
# ==========================================================


# Calculate GPA statistics for our analysis

gpa_summary = df.groupby(
    "AI_Use_Band"
)["GPA_Change"].agg(
    ["count", "median"]
).reindex(band_order)

gpa_summary["Decline_Percentage"] = (
    df.groupby("AI_Use_Band")["GPA_Change"]
    .apply(lambda x: (x < 0).mean() * 100)
)

print("\nGPA Change Across AI Usage Levels:")
print(gpa_summary.round(3))


# Only the columns this chart needs (keeps the HTML file small)

gpa_df = df[["Major_Category", "AI_Use_Band", "GPA_Change"]]


# Create academic major dropdown

majors = sorted(
    df["Major_Category"].unique().tolist()
)

major_dropdown = alt.binding_select(

    options=["All"] + majors,
    name="Academic Major: "

)

major_selection = alt.param(

    name="major_filter",
    value="All",
    bind=major_dropdown

)


# Filter the dataset by academic major

gpa_base = alt.Chart(gpa_df).transform_filter(

    (major_selection == "All")
    |
    (alt.datum.Major_Category == major_selection)

)


# Shared y scale. The extra headroom at the top leaves room
# for the decline-rate labels without covering any outliers.

gpa_y_scale = alt.Scale(domain=[min(-1.0, float(df["GPA_Change"].min()) - 0.05), max(1.3, float(df["GPA_Change"].max()) + 0.25)], nice=False)


# GPA boxplot

gpa_boxplot = gpa_base.mark_boxplot(

    size=32,
    color=blue,
    extent=1.5

).encode(

    x=alt.X(
        "AI_Use_Band:N",
        title="Weekly AI Usage Level",
        sort=band_order,
        axis=alt.Axis(labelAngle=0)
    ),

    y=alt.Y(
        "GPA_Change:Q",
        title="Change in GPA",
        scale=gpa_y_scale
    )

)


# Zero reference line
# Values below this line represent a decline in GPA

zero_data = pd.DataFrame({"zero": [0]})

zero_line = alt.Chart(zero_data).mark_rule(

    color="#777777",
    strokeDash=[5, 4],
    strokeWidth=1.5

).encode(

    y=alt.Y("zero:Q", scale=gpa_y_scale)

)


# Calculate median and GPA decline rate for each filtered group

gpa_stats = gpa_base.transform_calculate(

    GPA_Decline="datum.GPA_Change < 0 ? 1 : 0"

).transform_aggregate(

    Median_GPA="median(GPA_Change)",
    Decline_Rate="mean(GPA_Decline)",
    Lower_Quartile="q1(GPA_Change)",
    Upper_Quartile="q3(GPA_Change)",
    Records="count()",
    groupby=["AI_Use_Band"]

)

gpa_tooltip = [
    alt.Tooltip("AI_Use_Band:N", title="AI Usage Level"),
    alt.Tooltip("Median_GPA:Q", title="Median GPA Change",
                format=".3f"),
    alt.Tooltip("Lower_Quartile:Q", title="25th percentile", format=".3f"),
    alt.Tooltip("Upper_Quartile:Q", title="75th percentile", format=".3f"),
    alt.Tooltip("Decline_Rate:Q", title="GPA Decline Rate",
                format=".1%"),
    alt.Tooltip("Records:Q", title="Number of Records")
]


# Median labels (to the right of each box)

gpa_labels = gpa_stats.mark_text(

    align="left",
    baseline="middle",
    dx=19,
    fontSize=11,
    fontWeight="bold",
    color="#294c60"

).encode(

    x=alt.X(
        "AI_Use_Band:N",
        sort=band_order
    ),

    y=alt.Y("Median_GPA:Q", scale=gpa_y_scale),

    text=alt.Text(
        "Median_GPA:Q",
        format=".3f"
    ),

    tooltip=gpa_tooltip

)


# Decline-rate labels (along the top of the chart)

decline_labels = gpa_stats.transform_calculate(

    Decline_Label="'Decline: ' + format(datum.Decline_Rate, '.1%')"

).mark_text(

    align="center",
    baseline="top",
    fontSize=11,
    fontWeight="bold",
    color="#A04A47"

).encode(

    x=alt.X(
        "AI_Use_Band:N",
        sort=band_order
    ),

    y=alt.value(6),

    text="Decline_Label:N",

    tooltip=gpa_tooltip

)


# Combine the boxplot, reference line, and labels

chart2 = (
    zero_line
    + gpa_boxplot
    + gpa_labels
    + decline_labels
).add_params(

    major_selection

).properties(

    title=alt.TitleParams(
        text="GPA Change Across AI Usage Levels",
        subtitle=[
            "Dashed line: No GPA change",
            "Red labels: Share of records with a GPA decline"
        ],
        anchor="middle"
    ),

    width=440,
    height=340

).configure_axis(

    labelFontSize=12,
    titleFontSize=13

).configure_title(

    fontSize=15,
    subtitleFontSize=12

)

save_chart(chart2, "chart2")


# ==========================================================
# Visualization 3
# Traditional studying and skill retention: linked subgroup comparison
# ==========================================================

study_order = ["0–10", ">10–20", ">20"]
retention_df = df[["AI_Use_Band", "Traditional_Study_Hours", "Skill_Retention_Score"]].copy()
retention_df["Study_Band"] = pd.cut(
    retention_df["Traditional_Study_Hours"],
    bins=[0, 10, 20, float("inf")], labels=study_order,
    include_lowest=True
).astype(str)

print("\nMedian retention and group sizes:")
print(retention_df.groupby(["AI_Use_Band", "Study_Band"])["Skill_Retention_Score"].agg(["count", "median"]).round(2))

# Click a point to select an exact AI-use / study-hour subgroup.
subgroup = alt.selection_point(name="subgroup", fields=["AI_Use_Band", "Study_Band"],
                               on="click", clear="dblclick", toggle=False)
# Drag across the lower histogram to highlight a retention score interval.
brush = alt.selection_interval(name="score_range", encodings=["x"], clear="dblclick")
# Records inside the brush (nothing counts as inside until the brush is drawn).
in_brush = {"param": "score_range", "empty": False}

retention_base = alt.Chart(retention_df)
summary = retention_base.transform_aggregate(
    Median_Retention="median(Skill_Retention_Score)", Records="count()",
    groupby=["AI_Use_Band", "Study_Band"]
).encode(
    x=alt.X("Study_Band:N", sort=study_order, title="Traditional study hours per week", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("Median_Retention:Q", title="Median skill retention score", scale=alt.Scale(domain=[65, 85], zero=False)),
    color=alt.Color("AI_Use_Band:N", title="AI usage", sort=band_order,
        scale=alt.Scale(domain=band_order, range=["#365B73", "#39766A", "#9A5B19", "#963D39"]),
        legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("AI_Use_Band:N", title="AI usage"), alt.Tooltip("Study_Band:N", title="Study hours"),
             alt.Tooltip("Median_Retention:Q", title="Median retention", format=".2f"),
             alt.Tooltip("Records:Q", title="Group size")]
)
# The dot plot uses a labeled 65–85 axis to reveal modest differences.
# Horizontal offsets keep the four groups separate.
points = summary.mark_circle(size=115).encode(
    xOffset=alt.XOffset("AI_Use_Band:N", sort=band_order),
    opacity=alt.condition(subgroup, alt.value(1), alt.value(0.22))
).add_params(subgroup)
# Direct labels match the numbers used in the written interpretation.
labels = summary.mark_text(dy=-11, fontSize=11, fontWeight="bold").encode(
    xOffset=alt.XOffset("AI_Use_Band:N", sort=band_order),
    text=alt.Text("Median_Retention:Q", format=".2f"),
    opacity=alt.condition(subgroup, alt.value(1), alt.value(0.22))
)
upper = (points + labels).properties(width=680, height=205,
    title=alt.TitleParams(text="Median retention by traditional study time and AI use",
        subtitle="Vertical scale: 65–85 points; select a colored point to explore its group"))

selected = retention_base.transform_filter(subgroup)
hist_x = alt.X("Skill_Retention_Score:Q", bin=alt.Bin(step=5, extent=[0, 100]),
               title="Skill retention score", scale=alt.Scale(domain=[0, 100]))
hist_y = alt.Y("count():Q", title="Number of records")
hist_tip = [alt.Tooltip("Skill_Retention_Score:Q", bin=True, title="Score range"),
            alt.Tooltip("count():Q", title="Records")]
histogram = selected.mark_bar(color=green).encode(x=hist_x, y=hist_y, tooltip=hist_tip).add_params(brush)
# Darker bars show the records that fall inside the dragged score range.
in_range = selected.transform_filter(in_brush).mark_bar(color="#2D5F56").encode(
    x=hist_x, y=hist_y, tooltip=hist_tip)
median = selected.transform_aggregate(Median="median(Skill_Retention_Score)", Records="count()").transform_filter("datum.Records > 0")
rule = median.mark_rule(color=orange, strokeDash=[5, 4], strokeWidth=2).encode(
    x=alt.X("Median:Q", scale=alt.Scale(domain=[0, 100])),
    tooltip=[alt.Tooltip("Median:Q", format=".2f"), alt.Tooltip("Records:Q", title="Selected subgroup size")]
)
# Display how many records fall in the brushed score range (shown only while brushing).
count_label = selected.transform_filter(in_brush).transform_aggregate(N="count()").transform_filter("datum.N > 0").transform_calculate(
    Label="'Highlighted: ' + format(datum.N, ',') + ' records'"
).mark_text(align="left", baseline="top", color="#263b49", fontSize=12, fontWeight="bold", dx=5, dy=5).encode(
    x=alt.value(0), y=alt.value(0), text="Label:N"
)
lower = (histogram + in_range + rule + count_label).properties(width=680, height=200,
    title=alt.TitleParams(text="Retention distribution of selected subgroup",
                          subtitle="All records until a dot is selected. Orange dashed line: median"))
chart3 = alt.vconcat(upper, lower, spacing=22).configure_axis(
    labelFontSize=12, titleFontSize=13
).configure_title(fontSize=15, subtitleFontSize=12)
save_chart(chart3, "chart3")


# ==========================================================
# Visualization 4
# Connecting the Dots
# ==========================================================


# Select numerical attributes

correlation_columns = [

    "Weekly_GenAI_Hours",
    "Traditional_Study_Hours",
    "GPA_Change",
    "Perceived_AI_Dependency",
    "Anxiety_Level_During_Exams",
    "Skill_Retention_Score"

]

correlation_data = df[correlation_columns].copy()


# Rename variables for readability

variable_order = [

    "AI Hours",
    "Study Hours",
    "GPA Change",
    "AI Dependency",
    "Exam Anxiety",
    "Skill Retention"

]

correlation_data.columns = variable_order


# Calculate correlations

corr = correlation_data.corr()

print("\nCorrelation Matrix:")
print(corr.round(3))


# Convert the matrix into long format

corr_long = corr.stack().reset_index()

corr_long.columns = [

    "Variable_1",
    "Variable_2",
    "Correlation"

]


# Drop the diagonal: every variable correlates perfectly with itself.
corr_long = corr_long[corr_long["Variable_1"] != corr_long["Variable_2"]].copy()

# Heatmap

heatmap = alt.Chart(corr_long).mark_rect().encode(

    x=alt.X(
        "Variable_1:N",
        title=None,
        sort=variable_order,
        axis=alt.Axis(labelAngle=-45)
    ),

    y=alt.Y(
        "Variable_2:N",
        title=None,
        sort=variable_order
    ),

    color=alt.Color(
        "Correlation:Q",
        title="Correlation",
        scale=alt.Scale(
            domain=[-1, 0, 1],
            range=[red, "#F5F5F5", blue]
        )
    ),

    tooltip=[
        alt.Tooltip("Variable_1:N", title="Variable 1"),
        alt.Tooltip("Variable_2:N", title="Variable 2"),
        alt.Tooltip("Correlation:Q", format=".3f")
    ]

)


# Correlation labels

correlation_labels = alt.Chart(
    corr_long
).mark_text(

    fontSize=12

).encode(

    x=alt.X(
        "Variable_1:N",
        sort=variable_order
    ),

    y=alt.Y(
        "Variable_2:N",
        sort=variable_order
    ),

    text=alt.Text(
        "Correlation:Q",
        format=".2f"
    ),

    color=alt.condition(

        "abs(datum.Correlation) > 0.60",

        alt.value("white"),
        alt.value("black")

    )

)


# Combine the heatmap and labels

chart4 = (
    heatmap + correlation_labels
).properties(

    title="Relationships Between Student Learning Variables",
    width=360,
    height=360

).configure_axis(

    labelFontSize=11

).configure_title(

    fontSize=14

)

save_chart(chart4, "chart4")


# ==========================================================
# Visualization 5
# Burnout Risk Across AI Usage Levels
# (The Tableau Sankey diagram is embedded separately in index.html)
# ==========================================================


# Percentage of records at each burnout level within each AI-use band

burnout_counts = pd.crosstab(

    df["AI_Use_Band"],
    df["Burnout_Risk_Level"]

).reindex(band_order)

burnout_summary = burnout_counts.div(
    burnout_counts.sum(axis=1),
    axis=0
) * 100

print("\nBurnout Risk Percentages by AI Usage:")
print(burnout_summary.round(1))


# Examine burnout risk within the Very High AI-use group

very_high_users = df[
    df["AI_Use_Band"] == "Very High"
]

purpose_burnout = very_high_users.groupby(

    "Primary_Use_Case"

)["Burnout_Risk_Level"].apply(

    lambda x: (x == "High").mean() * 100

)

print("\nHigh Burnout Risk Among Very High AI Users:")
print(purpose_burnout.round(1))
print("\nHigh-risk counts by AI usage:")
print(burnout_counts)

print("\nRecords per Use Case Among Very High AI Users:")
print(very_high_users["Primary_Use_Case"].value_counts())


# ==========================================================
# Supporting statistics quoted in the written analysis
# ==========================================================

humanities_hours = df[df["Major_Category"] == "Humanities"]["Weekly_GenAI_Hours"]
stem_hours = df[df["Major_Category"] == "STEM"]["Weekly_GenAI_Hours"]
stem_median = stem_hours.median()

print("\nSupporting statistics:")
print(
    "Humanities students above the STEM median:",
    round((humanities_hours > stem_median).mean() * 100, 1), "%"
)
print(
    "Very High share (STEM / Humanities):",
    round((stem_hours > 15).mean() * 100, 1), "% /",
    round((humanities_hours > 15).mean() * 100, 1), "%"
)
print(
    "Skill retention standard deviation:",
    round(df["Skill_Retention_Score"].std(), 2)
)
print(
    "Variation explained (r squared), study hours vs GPA change:",
    round(corr.loc["Study Hours", "GPA Change"] ** 2 * 100, 1), "%"
)
print(
    "Variation explained (r squared), AI hours vs GPA change:",
    round(corr.loc["AI Hours", "GPA Change"] ** 2 * 100, 1), "%"
)
print(
    "Lowest GPA change by AI band:",
    df.groupby("AI_Use_Band")["GPA_Change"].min().reindex(band_order).round(2).to_dict()
)


# ==================== Export Complete ====================

print("\nAll four Altair visualizations have been exported to the charts folder.")
