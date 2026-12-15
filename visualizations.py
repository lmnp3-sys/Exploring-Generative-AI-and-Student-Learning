from pathlib import Path
import json
import vl_convert as vl
import altair as alt
import pandas as pd


# ==================== Data Preparation ====================

alt.data_transformers.disable_max_rows()

root = Path(__file__).resolve().parent

charts = root / "charts"

charts.mkdir(exist_ok=True)


# Create a local Vega JavaScript bundle if it does not exist.
# This allows exported charts to use local visualization dependencies.

if not (charts / "vega-bundle.js").exists():

    (charts / "vega-bundle.js").write_text(
        vl.javascript_bundle(vl_version="5.20"),
        encoding="utf-8"
    )


# Load the cleaned dataset

df = pd.read_csv(
    root / "data/ai_student_impact_cleaned_sample_8000_dataset.csv"
)


# Validate the dataset

assert df.shape == (8000, 13)
assert not df.isna().any().any()
assert not df.duplicated().any()

assert (
    df.Post_Semester_GPA
    - df.Pre_Semester_GPA
    - df.GPA_Change
).abs().max() < 1e-7

assert (
    df.Weekly_GenAI_Hours
    + df.Traditional_Study_Hours
    - df.Total_Study_Hours
).abs().max() < 1e-7


print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())


# ==================== Shared Helpers ====================

EMBED_STYLE = """
<style>

    body {
        margin: 0;
        font-family: Arial, Helvetica, sans-serif;
        overflow-x: auto;
    }

    #vis {
        display: block;
        width: fit-content;
        margin: 0 auto;
    }

    .vega-bindings {
        margin-top: 6px;
    }

    .vega-bindings,
    .vega-bindings label,
    .vega-bindings select,
    .vega-bindings span {
        font-family: Arial, Helvetica, sans-serif;
        font-size: 13px;
        color: #333333;
    }

</style>
"""


def save_chart(chart, name):

    """Export an Altair visualization using the local Vega bundle."""

    spec = json.dumps(
        chart.to_dict(),
        separators=(",", ":")
    ).replace("</", "<\\/")

    html = f"""
    <!DOCTYPE html>
    <html lang="en">

    <head>

        <meta charset="UTF-8">

        <title>Beyond the Grades: {name}</title>

        {EMBED_STYLE}

        <script src="vega-bundle.js"></script>

    </head>

    <body>

        <div id="vis"></div>

        <script>

            vegaEmbed(
                '#vis',
                {spec},
                {{actions: false, renderer: 'svg'}}
            );

        </script>

    </body>

    </html>
    """

    (charts / f"{name}.html").write_text(
        html,
        encoding="utf-8"
    )

    print(f"Exported {name}.html")


# ==================== Color Scheme ====================

blue = "#4C78A8"
orange = "#E69545"
green = "#72A59B"
red = "#C66B68"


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


# Calculate mean, median and group size

major_summary = df.groupby(
    "Major_Category"
)["Weekly_GenAI_Hours"].agg(
    ["mean", "median", "count"]
).reset_index()

major_summary["mean"] = major_summary["mean"].round(2)
major_summary["median"] = major_summary["median"].round(2)


# Calculate additional statistics for tooltips

stem_reference = df.loc[
    df["Major_Category"] == "STEM",
    "Weekly_GenAI_Hours"
].median()

major_extra = df.groupby(
    "Major_Category"
)["Weekly_GenAI_Hours"].agg(

    Very_High_Share=lambda x: (x > 15).mean(),

    Above_STEM_Median=lambda x: (
        x > stem_reference
    ).mean()

).reset_index()

major_summary = major_summary.merge(
    major_extra,
    on="Major_Category"
)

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

        alt.Tooltip(
            "Major_Category:N",
            title="Major"
        ),

        alt.Tooltip(
            "mean:Q",
            title="Mean AI Hours",
            format=".2f"
        ),

        alt.Tooltip(
            "median:Q",
            title="Median AI Hours",
            format=".2f"
        ),

        alt.Tooltip(
            "count:Q",
            title="Number of Records"
        ),

        alt.Tooltip(
            "Very_High_Share:Q",
            title="Using AI >15 hours/week",
            format=".1%"
        ),

        alt.Tooltip(
            "Above_STEM_Median:Q",
            title=f"Above STEM median ({stem_reference:.2f} h)",
            format=".1%"
        )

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


# Combine the chart layers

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


# Calculate GPA summary statistics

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


# Keep only the columns needed by this visualization

gpa_df = df[
    [
        "Major_Category",
        "AI_Use_Band",
        "GPA_Change"
    ]
]


# Create the academic major dropdown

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


# Filter by selected academic major

gpa_base = alt.Chart(gpa_df).transform_filter(

    "major_filter === 'All' || datum.Major_Category === major_filter"

)


# Shared GPA axis

gpa_y_scale = alt.Scale(

    domain=[
        min(-1.0, float(df["GPA_Change"].min()) - 0.05),
        max(1.3, float(df["GPA_Change"].max()) + 0.25)
    ],

    nice=False

)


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

zero_data = pd.DataFrame({"zero": [0]})

zero_line = alt.Chart(zero_data).mark_rule(

    color="#777777",
    strokeDash=[5, 4],
    strokeWidth=1.5

).encode(

    y=alt.Y(
        "zero:Q",
        scale=gpa_y_scale
    )

)


# Calculate filtered GPA statistics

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


# GPA tooltip

gpa_tooltip = [

    alt.Tooltip(
        "AI_Use_Band:N",
        title="AI Usage Level"
    ),

    alt.Tooltip(
        "Median_GPA:Q",
        title="Median GPA Change",
        format=".3f"
    ),

    alt.Tooltip(
        "Lower_Quartile:Q",
        title="25th percentile",
        format=".3f"
    ),

    alt.Tooltip(
        "Upper_Quartile:Q",
        title="75th percentile",
        format=".3f"
    ),

    alt.Tooltip(
        "Decline_Rate:Q",
        title="GPA Decline Rate",
        format=".1%"
    ),

    alt.Tooltip(
        "Records:Q",
        title="Number of Records"
    )

]


# Median GPA labels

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

    y=alt.Y(
        "Median_GPA:Q",
        scale=gpa_y_scale
    ),

    text=alt.Text(
        "Median_GPA:Q",
        format=".3f"
    ),

    tooltip=gpa_tooltip

)


# GPA decline-rate labels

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


# Combine the chart layers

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
# Traditional Studying and Skill Retention
# ==========================================================


study_order = [
    "0–10",
    ">10–20",
    ">20"
]


# Prepare the retention dataset

retention_df = df[
    [
        "AI_Use_Band",
        "Traditional_Study_Hours",
        "Skill_Retention_Score"
    ]
].copy()


# Create study-hour categories

retention_df["Study_Band"] = pd.cut(

    retention_df["Traditional_Study_Hours"],

    bins=[0, 10, 20, float("inf")],

    labels=study_order,

    include_lowest=True

).astype(str)


# Print supporting retention statistics

print("\nMedian Retention and Group Sizes:")

print(

    retention_df.groupby(
        ["AI_Use_Band", "Study_Band"]
    )["Skill_Retention_Score"].agg(
        ["count", "median"]
    ).round(2)

)


# Point selection for the upper chart

subgroup = alt.selection_point(

    name="subgroup",

    fields=[
        "AI_Use_Band",
        "Study_Band"
    ],

    on="click",
    clear="dblclick",
    toggle=False

)


# Interval selection for the lower histogram

brush = alt.selection_interval(

    name="score_range",
    encodings=["x"],
    clear="dblclick"

)

in_brush = {
    "param": "score_range",
    "empty": False
}


# Base retention chart

retention_base = alt.Chart(retention_df)


# Aggregate median retention and subgroup size

summary = retention_base.transform_aggregate(

    Median_Retention="median(Skill_Retention_Score)",
    Records="count()",

    groupby=[
        "AI_Use_Band",
        "Study_Band"
    ]

).encode(

    x=alt.X(

        "Study_Band:N",

        sort=study_order,

        title="Traditional study hours per week",

        axis=alt.Axis(labelAngle=0)

    ),

    y=alt.Y(

        "Median_Retention:Q",

        title="Median skill retention score",

        scale=alt.Scale(
            domain=[65, 85],
            zero=False
        )

    ),

    color=alt.Color(

        "AI_Use_Band:N",

        title="AI usage",

        sort=band_order,

        scale=alt.Scale(

            domain=band_order,

            range=[
                "#365B73",
                "#39766A",
                "#9A5B19",
                "#963D39"
            ]

        ),

        legend=alt.Legend(
            orient="top",
            direction="horizontal",
        )

    ),

    tooltip=[

        alt.Tooltip(
            "AI_Use_Band:N",
            title="AI usage"
        ),

        alt.Tooltip(
            "Study_Band:N",
            title="Study hours"
        ),

        alt.Tooltip(
            "Median_Retention:Q",
            title="Median retention",
            format=".2f"
        ),

        alt.Tooltip(
            "Records:Q",
            title="Group size"
        )

    ]

)


# Median retention dots

points = summary.mark_circle(

    size=115

).encode(

    xOffset=alt.XOffset(
        "AI_Use_Band:N",
        sort=band_order
    ),

    opacity=alt.condition(

        subgroup,

        alt.value(1),

        alt.value(0.35)

    )

).add_params(

    subgroup

)


# Median score labels above the dots

labels = summary.mark_text(

    dy=-11,
    fontSize=11,
    fontWeight="bold"

).encode(

    xOffset=alt.XOffset(
        "AI_Use_Band:N",
        sort=band_order
    ),

    text=alt.Text(
        "Median_Retention:Q",
        format=".2f"
    ),

    opacity=alt.condition(

        subgroup,

        alt.value(1),

        alt.value(0.22)

    )

)


# NEW: Subgroup-size labels below the dots

sizes = summary.mark_text(

    dy=14,
    fontSize=10

).encode(

    xOffset=alt.XOffset(
        "AI_Use_Band:N",
        sort=band_order
    ),

    text="GroupSize:N",

    opacity=alt.condition(

        subgroup,

        alt.value(1),

        alt.value(0.22)

    )

).transform_calculate(

    GroupSize="'n=' + format(datum.Records, ',')"

)


# Combine the upper chart

upper = (

    points
    + labels
    + sizes

).properties(

    width=680,
    height=230,

    title=alt.TitleParams(

        text="Median retention by traditional study time and AI use",

        subtitle="Vertical scale: 65–85 points; select a colored point to explore its group"

    )

)


# Filter the histogram using the selected subgroup

selected = retention_base.transform_filter(

    subgroup

)


# Shared histogram encodings

hist_x = alt.X(

    "Skill_Retention_Score:Q",

    bin=alt.Bin(
        step=5,
        extent=[0, 100]
    ),

    title="Skill retention score",

    scale=alt.Scale(
        domain=[0, 100]
    )

)

hist_y = alt.Y(

    "count():Q",
    title="Number of records"

)

hist_tip = [

    alt.Tooltip(
        "Skill_Retention_Score:Q",
        bin=True,
        title="Score range"
    ),

    alt.Tooltip(
        "count():Q",
        title="Records"
    )

]


# Retention histogram

histogram = selected.mark_bar(

    color=green

).encode(

    x=hist_x,
    y=hist_y,
    tooltip=hist_tip

).add_params(

    brush

)


# Highlight the brushed records

in_range = selected.transform_filter(

    in_brush

).mark_bar(

    color="#2D5F56"

).encode(

    x=hist_x,
    y=hist_y,
    tooltip=hist_tip

)


# Calculate the median of the selected subgroup

median = selected.transform_aggregate(

    Median="median(Skill_Retention_Score)",

    Records="count()"

).transform_filter(

    "datum.Records > 0"

)


# Median reference line

rule = median.mark_rule(

    color=orange,
    strokeDash=[5, 4],
    strokeWidth=2

).encode(

    x=alt.X(

        "Median:Q",

        scale=alt.Scale(domain=[0, 100])

    ),

    tooltip=[

        alt.Tooltip(
            "Median:Q",
            title="Median retention",
            format=".2f"
        ),

        alt.Tooltip(
            "Records:Q",
            title="Selected subgroup size"
        )

    ]

)


# Display the number of records in the brushed range

count_label = selected.transform_filter(

    in_brush

).transform_aggregate(

    N="count()"

).transform_filter(

    "datum.N > 0"

).transform_calculate(

    Label="'Highlighted: ' + format(datum.N, ',') + ' records'"

).mark_text(

    align="left",
    baseline="top",
    color="#263b49",
    fontSize=12,
    fontWeight="bold",
    dx=5,
    dy=5

).encode(

    x=alt.value(0),

    y=alt.value(0),

    text="Label:N"

)


# Combine the lower chart

lower = (

    histogram
    + in_range
    + rule
    + count_label

).properties(

    width=680,

    height=200,

    title=alt.TitleParams(

        text="Retention distribution of selected subgroup",

        subtitle="All records until a dot is selected. Orange dashed line: median"

    )

)


# Combine both coordinated views

chart3 = alt.vconcat(

    upper,

    lower,

    spacing=22

).configure_axis(

    labelFontSize=12,

    titleFontSize=13

).configure_title(

    fontSize=15,

    subtitleFontSize=12

)

save_chart(chart3, "chart3")


# ==========================================================
# Visualization 4
# Triangular Correlation Heatmap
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


# Calculate Pearson correlations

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


# NEW: Keep only one triangle of the matrix.
# Remove both self-correlations and mirrored correlations.

corr_long = corr_long[

    corr_long["Variable_1"].map(variable_order.index)

    <

    corr_long["Variable_2"].map(variable_order.index)

].copy()


# Verify that only the 15 unique relationships remain

assert len(corr_long) == 15


# Heatmap

heatmap = alt.Chart(corr_long).mark_rect().encode(

    x=alt.X(

        "Variable_1:N",

        title=None,

        sort=variable_order,

        scale=alt.Scale(domain=variable_order),

        axis=alt.Axis(labelAngle=-45)

    ),

    y=alt.Y(

        "Variable_2:N",

        title=None,

        sort=variable_order,

        scale=alt.Scale(domain=variable_order)

    ),

    color=alt.Color(

        "Correlation:Q",

        title="Correlation",

        scale=alt.Scale(

            domain=[-1, 0, 1],

            range=[
                red,
                "#F5F5F5",
                blue
            ]

        )

    ),

    tooltip=[

        alt.Tooltip(
            "Variable_1:N",
            title="Variable 1"
        ),

        alt.Tooltip(
            "Variable_2:N",
            title="Variable 2"
        ),

        alt.Tooltip(
            "Correlation:Q",
            format=".3f"
        )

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

        sort=variable_order,

        scale=alt.Scale(domain=variable_order)

    ),

    y=alt.Y(

        "Variable_2:N",

        sort=variable_order,

        scale=alt.Scale(domain=variable_order)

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


# Combine heatmap and numerical labels

chart4 = (

    heatmap
    + correlation_labels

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
# Visualization 5a
# 100% Stacked Burnout-Risk Bar Chart
# ==========================================================


# Calculate counts by AI usage and burnout risk

burnout_counts = pd.crosstab(

    df["AI_Use_Band"],

    df["Burnout_Risk_Level"]

).reindex(band_order)


# Calculate within-group percentages

burnout_summary = burnout_counts.div(

    burnout_counts.sum(axis=1),

    axis=0

) * 100


print("\nBurnout Risk Percentages by AI Usage:")

print(burnout_summary.round(1))


# Prepare the horizontal stacked bar segments

rows = []

for band in band_order:

    total = int(
        burnout_counts.loc[band].sum()
    )

    left = 0.0

    for risk in ["High", "Medium", "Low"]:

        count = int(
            burnout_counts.loc[band, risk]
        )

        share = count / total

        rows.append({

            "Band": band,

            "Risk": risk,

            "Left": left,

            "Right": left + share,

            "Center": left + share / 2,

            "Share": share,

            "Records": count,

            "Total": total,

            "Label": f"{share:.1%}",

            "Ink": "white" if risk == "High" else "#263b49"

        })

        left += share


# Convert the prepared segments into a DataFrame

burnout_long = pd.DataFrame(rows)


# Base chart

base5 = alt.Chart(burnout_long).encode(

    y=alt.Y(

        "Band:N",

        title=None,

        sort=band_order

    )

)


# Horizontal 100% stacked bars

bars = base5.mark_bar(

    size=32

).encode(

    x=alt.X(

        "Left:Q",

        scale=alt.Scale(
            domain=[0, 1]
        ),

        axis=alt.Axis(
            format=".0%"
        ),

        title="Share within each AI-use group"

    ),

    x2="Right:Q",

    color=alt.Color(

        "Risk:N",

        title="Burnout risk",

        legend=alt.Legend(
            orient="top"
        ),

        scale=alt.Scale(

            domain=[
                "High",
                "Medium",
                "Low"
            ],

            range=[
                "#963D39",
                "#EAC48F",
                "#B9D7E7"
            ]

        )

    ),

    tooltip=[

        alt.Tooltip(
            "Band:N",
            title="AI usage"
        ),

        alt.Tooltip(
            "Risk:N",
            title="Burnout risk"
        ),

        alt.Tooltip(
            "Share:Q",
            title="Share",
            format=".1%"
        ),

        alt.Tooltip(
            "Records:Q",
            title="Number of records"
        ),

        alt.Tooltip(
            "Total:Q",
            title="Group size"
        )

    ]

)


# Percentage labels
# Avoid placing labels inside very narrow segments.

values = base5.transform_filter(

    "datum.Share >= 0.075"

).mark_text(

    fontSize=11,

    fontWeight="bold"

).encode(

    x="Center:Q",

    text="Label:N",

    color=alt.Color(

        "Ink:N",

        scale=None,

        legend=None

    )

)


# Combine bars and percentage labels

chart5 = (

    bars
    + values

).properties(

    width=460,

    height=200,

    title="Burnout risk by weekly AI use"

).resolve_scale(

    color="independent"

).configure_axis(

    labelFontSize=12,

    titleFontSize=12

)

save_chart(chart5, "chart5")


# ==========================================================
# Visualization 5b
# Tableau Sankey Supporting Data
# ==========================================================


# Recreate the weighted paths used by the Sankey diagram

paths = df.groupby(

    [

        "AI_Use_Band",

        "Primary_Use_Case",

        "Burnout_Risk_Level"

    ]

).size().reset_index(

    name="Student Count"

)

paths.columns = [

    "AI Use Band",

    "Primary Purpose",

    "Burnout Risk",

    "Student Count"

]

paths["Primary Purpose"] = (

    paths["Primary Purpose"].str.replace(

        "_",

        " ",

        regex=False

    )

)


# Validate the Sankey counts

assert len(paths) == 60

assert paths["Student Count"].sum() == len(df)


# Export the supporting Tableau dataset

(root / "tableau").mkdir(exist_ok=True)

paths.to_csv(

    root / "tableau/Group7_Learning_Pathways.csv",

    index=False

)


# ==========================================================
# Supporting Burnout Statistics
# ==========================================================


# Examine the Very High AI-use subgroup

very_high_users = df[

    df["AI_Use_Band"] == "Very High"

]


# Calculate high burnout-risk proportions by purpose

purpose_burnout = very_high_users.groupby(

    "Primary_Use_Case"

)["Burnout_Risk_Level"].apply(

    lambda x: (x == "High").mean() * 100

)


print("\nHigh Burnout Risk Among Very High AI Users:")

print(purpose_burnout.round(1))


print("\nBurnout Counts by AI Usage:")

print(burnout_counts)


print("\nRecords per Use Case Among Very High AI Users:")

print(
    very_high_users["Primary_Use_Case"].value_counts()
)


# ==========================================================
# Additional Statistics for the Written Analysis
# ==========================================================


humanities_hours = df[

    df["Major_Category"] == "Humanities"

]["Weekly_GenAI_Hours"]


stem_hours = df[

    df["Major_Category"] == "STEM"

]["Weekly_GenAI_Hours"]


stem_median = stem_hours.median()


print("\nSupporting Statistics:")


print(

    "Humanities records above the STEM median:",

    round(
        (humanities_hours > stem_median).mean() * 100,
        1
    ),

    "%"

)


print(

    "Very High share (STEM / Humanities):",

    round(
        (stem_hours > 15).mean() * 100,
        1
    ),

    "% /",

    round(
        (humanities_hours > 15).mean() * 100,
        1
    ),

    "%"

)


print(

    "Skill retention standard deviation:",

    round(
        df["Skill_Retention_Score"].std(),
        2
    )

)


print(

    "Variation explained (r squared), study hours vs GPA change:",

    round(
        corr.loc["Study Hours", "GPA Change"] ** 2 * 100,
        1
    ),

    "%"

)


print(

    "Variation explained (r squared), AI hours vs GPA change:",

    round(
        corr.loc["AI Hours", "GPA Change"] ** 2 * 100,
        1
    ),

    "%"

)


print(

    "Lowest GPA change by AI band:",

    df.groupby("AI_Use_Band")["GPA_Change"]
    .min()
    .reindex(band_order)
    .round(2)
    .to_dict()

)


# ==================== Export Complete ====================

print(
    "\nAll five Altair visualizations and Tableau path counts "
    "have been exported successfully!"
)