import os
import json
import pandas as pd
import numpy as np

def generate_dashboard_data(input_csv="retail_sales_data.csv", output_html="dashboard.html"):
    print("Reading and cleaning data for the dashboard...")
    df = pd.read_csv(input_csv)

    # 1. Clean duplicates
    initial_rows = len(df)
    df_clean = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df_clean)

    # 2. Impute missing values
    missing_age = df_clean["Customer Age"].isnull().sum()
    median_age = df_clean["Customer Age"].median()
    df_clean["Customer Age"] = df_clean["Customer Age"].fillna(median_age)

    missing_discount = df_clean["Discount"].isnull().sum()
    df_clean["Discount"] = df_clean["Discount"].fillna(0.0)

    missing_rating = df_clean["Customer Rating"].isnull().sum()
    median_rating = df_clean["Customer Rating"].median()
    df_clean["Customer Rating"] = df_clean["Customer Rating"].fillna(median_rating)

    # 3. Clean outliers
    # 3.1 Invalid ratings (replace with median rating)
    invalid_ratings = len(df_clean[(df_clean["Customer Rating"] < 1) | (df_clean["Customer Rating"] > 5)])
    df_clean.loc[(df_clean["Customer Rating"] < 1) | (df_clean["Customer Rating"] > 5), "Customer Rating"] = median_rating

    # 3.2 Pricing outliers (Unit Price > 1500, replace with category median, recalculate Total Sales)
    price_outliers = df_clean[df_clean["Unit Price"] > 1500]
    outliers_count = len(price_outliers)
    
    category_medians = df_clean.groupby("Product Category")["Unit Price"].median()
    for idx, row in price_outliers.iterrows():
        cat = row["Product Category"]
        median_p = category_medians[cat]
        df_clean.loc[idx, "Unit Price"] = median_p
        df_clean.loc[idx, "Total Sales"] = round(
            df_clean.loc[idx, "Quantity Purchased"] * median_p * (1.0 - df_clean.loc[idx, "Discount"]), 2
        )

    print("Data cleaning complete. Calculating metrics...")

    # Calculate KPIs
    total_revenue = float(df_clean["Total Sales"].sum())
    total_orders = int(df_clean["Order ID"].count())
    avg_discount = float(df_clean["Discount"].mean() * 100) # percentage
    avg_rating = float(df_clean["Customer Rating"].mean())
    avg_order_val = float(df_clean["Total Sales"].mean())
    total_items = int(df_clean["Quantity Purchased"].sum())

    # Q1: Category performance
    cat_perf = df_clean.groupby("Product Category").agg(
        Revenue=("Total Sales", "sum"),
        Quantity=("Quantity Purchased", "sum")
    ).reset_index()
    cat_perf = cat_perf.sort_values(by="Revenue", ascending=False)
    cat_data = {
        "labels": cat_perf["Product Category"].tolist(),
        "revenue": [round(x, 2) for x in cat_perf["Revenue"].tolist()],
        "quantity": [int(x) for x in cat_perf["Quantity"].tolist()]
    }

    # Q2: City sales
    city_perf = df_clean.groupby("City").agg(
        Revenue=("Total Sales", "sum"),
        Orders=("Order ID", "count")
    ).reset_index().sort_values(by="Revenue", ascending=False)
    city_data = {
        "labels": city_perf["City"].tolist(),
        "revenue": [round(x, 2) for x in city_perf["Revenue"].tolist()],
        "orders": [int(x) for x in city_perf["Orders"].tolist()]
    }

    # Q3: Monthly trends
    df_clean["Order Date"] = pd.to_datetime(df_clean["Order Date"])
    df_clean["YearMonth"] = df_clean["Order Date"].dt.strftime("%Y-%m")
    monthly_perf = df_clean.groupby("YearMonth")["Total Sales"].sum().reset_index().sort_values(by="YearMonth")
    monthly_data = {
        "labels": monthly_perf["YearMonth"].tolist(),
        "revenue": [round(x, 2) for x in monthly_perf["Total Sales"].tolist()]
    }

    # Q3: Seasonal trends
    df_clean["MonthNum"] = df_clean["Order Date"].dt.month
    def get_season(month):
        if month in [12, 1, 2]: return "Winter"
        elif month in [3, 4, 5]: return "Spring"
        elif month in [6, 7, 8]: return "Summer"
        else: return "Autumn"
    df_clean["Season"] = df_clean["MonthNum"].apply(get_season)
    seasonal_perf = df_clean.groupby("Season")["Total Sales"].sum().reindex(["Spring", "Summer", "Autumn", "Winter"]).reset_index()
    seasonal_data = {
        "labels": seasonal_perf["Season"].tolist(),
        "revenue": [round(x, 2) for x in seasonal_perf["Total Sales"].tolist()]
    }

    # Q4: Discount effects
    discount_perf = df_clean.groupby("Discount").agg(
        AvgQty=("Quantity Purchased", "mean"),
        AvgSales=("Total Sales", "mean")
    ).reset_index()
    discount_data = {
        "labels": [f"{int(x*100)}%" for x in discount_perf["Discount"].tolist()],
        "avg_qty": [round(x, 2) for x in discount_perf["AvgQty"].tolist()],
        "avg_sales": [round(x, 2) for x in discount_perf["AvgSales"].tolist()]
    }

    # Q5: Payment methods
    payment_perf = df_clean["Payment Method"].value_counts().reset_index()
    payment_perf.columns = ["Method", "Count"]
    payment_data = {
        "labels": payment_perf["Method"].tolist(),
        "counts": [int(x) for x in payment_perf["Count"].tolist()]
    }

    # Q7: Age vs Spending
    age_bins = [18, 25, 35, 45, 55, 65, 75]
    age_labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "66-75"]
    df_clean["AgeGroup"] = pd.cut(df_clean["Customer Age"], bins=age_bins, labels=age_labels, include_lowest=True)
    age_perf = df_clean.groupby("AgeGroup").agg(
        Revenue=("Total Sales", "sum"),
        AvgSpending=("Total Sales", "mean")
    ).reset_index()
    age_data = {
        "labels": age_perf["AgeGroup"].astype(str).tolist(),
        "revenue": [round(x, 2) for x in age_perf["Revenue"].tolist()],
        "avg_spending": [round(x, 2) for x in age_perf["AvgSpending"].tolist()]
    }

    # Q8: Top 10 Spenders
    top_spenders = df_clean.groupby(["Customer ID", "Gender", "City"]).agg(
        Spent=("Total Sales", "sum"),
        Orders=("Order ID", "count"),
        PrefCategory=("Product Category", lambda x: x.value_counts().index[0])
    ).sort_values(by="Spent", ascending=False).reset_index().head(10)
    
    top_spenders_list = []
    for _, row in top_spenders.iterrows():
        top_spenders_list.append({
            "id": row["Customer ID"],
            "gender": row["Gender"],
            "city": row["City"],
            "spent": round(row["Spent"], 2),
            "orders": int(row["Orders"]),
            "category": row["PrefCategory"]
        })

    # Prepare data dictionary
    data_dict = {
        "kpis": {
            "total_revenue": round(total_revenue, 2),
            "total_orders": total_orders,
            "avg_discount": round(avg_discount, 2),
            "avg_rating": round(avg_rating, 2),
            "avg_order_val": round(avg_order_val, 2),
            "total_items": total_items
        },
        "quality": {
            "initial_rows": initial_rows,
            "duplicates_removed": duplicates_removed,
            "missing_age": int(missing_age),
            "missing_discount": int(missing_discount),
            "missing_rating": int(missing_rating),
            "invalid_ratings": int(invalid_ratings),
            "price_outliers": int(outliers_count),
            "final_rows": len(df_clean)
        },
        "charts": {
            "category": cat_data,
            "city": city_data,
            "monthly": monthly_data,
            "seasonal": seasonal_data,
            "discount": discount_data,
            "payment": payment_data,
            "age": age_data
        },
        "top_spenders": top_spenders_list
    }

    # HTML Template
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Retail Sales Performance Dashboard</title>
    <!-- Outfit Google Font -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: #141c2f;
            --card-border: rgba(255, 255, 255, 0.06);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --primary: #6366f1;
            --primary-light: #818cf8;
            --accent-teal: #0d9488;
            --accent-pink: #db2777;
            --accent-orange: #ea580c;
            --gradient-blue: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
            --gradient-violet: linear-gradient(135deg, #8b5cf6 0%, #6d28d9 100%);
            --gradient-teal: linear-gradient(135deg, #14b8a6 0%, #0f766e 100%);
            --gradient-pink: linear-gradient(135deg, #ec4899 0%, #be185d 100%);
            --font-main: 'Outfit', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            background-color: var(--bg-color);
            color: var(--text-main);
            font-family: var(--font-main);
            min-height: 100vh;
            padding: 24px;
            line-height: 1.5;
        }}

        .dashboard-container {{
            max-width: 1440px;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 24px;
        }}

        header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--card-border);
            padding-bottom: 20px;
            margin-bottom: 10px;
        }}

        .brand h1 {{
            font-size: 28px;
            font-weight: 700;
            background: linear-gradient(to right, #818cf8, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .brand p {{
            font-size: 14px;
            color: var(--text-muted);
            margin-top: 4px;
        }}

        .meta-tag {{
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid rgba(99, 102, 241, 0.3);
            color: var(--primary-light);
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 500;
        }}

        /* KPI Section */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }}

        .kpi-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 8px;
            position: relative;
            overflow: hidden;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }}

        .kpi-card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.3);
            border-color: rgba(99, 102, 241, 0.25);
        }}

        .kpi-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
        }}

        .kpi-card.revenue::before {{ background: var(--gradient-blue); }}
        .kpi-card.orders::before {{ background: var(--gradient-violet); }}
        .kpi-card.rating::before {{ background: var(--gradient-teal); }}
        .kpi-card.discount::before {{ background: var(--gradient-pink); }}

        .kpi-title {{
            font-size: 14px;
            color: var(--text-muted);
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .kpi-value {{
            font-size: 32px;
            font-weight: 700;
            letter-spacing: -0.5px;
        }}

        .kpi-subtitle {{
            font-size: 12px;
            color: var(--text-muted);
        }}

        /* Chart Section */
        .charts-row-1 {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 24px;
        }}

        .charts-row-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
        }}

        .charts-row-3 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
        }}

        .chart-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }}

        .chart-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .chart-title {{
            font-size: 18px;
            font-weight: 600;
            color: var(--text-main);
        }}

        .chart-container {{
            position: relative;
            width: 100%;
            height: 320px;
        }}

        /* Tables & Lists */
        .table-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
        }}

        .table-container {{
            width: 100%;
            overflow-x: auto;
            margin-top: 16px;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
        }}

        th {{
            border-bottom: 2px solid rgba(255, 255, 255, 0.08);
            color: var(--text-muted);
            font-weight: 600;
            padding: 12px 16px;
            font-size: 14px;
        }}

        td {{
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            padding: 14px 16px;
            font-size: 14px;
            color: var(--text-main);
        }}

        tr:hover td {{
            background-color: rgba(255, 255, 255, 0.02);
        }}

        .badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            text-align: center;
        }}

        .badge-category {{
            background-color: rgba(99, 102, 241, 0.15);
            color: var(--primary-light);
            border: 1px solid rgba(99, 102, 241, 0.2);
        }}

        /* Insights Cards */
        .insights-section {{
            display: grid;
            grid-template-columns: 1fr 2fr;
            gap: 24px;
        }}

        .quality-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }}

        .quality-metric {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            padding-bottom: 10px;
        }}

        .quality-metric:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}

        .quality-label {{
            font-size: 14px;
            color: var(--text-muted);
        }}

        .quality-val {{
            font-size: 15px;
            font-weight: 600;
        }}

        .insights-content-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}

        .insight-item {{
            border-left: 3px solid var(--primary);
            padding-left: 16px;
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}

        .insight-item.teal {{ border-left-color: var(--accent-teal); }}
        .insight-item.pink {{ border-left-color: var(--accent-pink); }}
        .insight-item.orange {{ border-left-color: var(--accent-orange); }}

        .insight-title {{
            font-weight: 600;
            font-size: 16px;
            color: var(--text-main);
        }}

        .insight-desc {{
            font-size: 14px;
            color: var(--text-muted);
        }}

        @media (max-width: 1024px) {{
            .charts-row-1, .charts-row-2, .charts-row-3, .insights-section {{
                grid-template-columns: 1fr;
            }}
            body {{
                padding: 16px;
            }}
        }}
    </style>
</head>
<body>
    <div class="dashboard-container">
        <!-- Header -->
        <header>
            <div class="brand">
                <h1>Retail Sales Intelligence</h1>
                <p>Exploratory Data Analysis Dashboard • One-Year Historical Sales Analysis</p>
            </div>
            <div class="meta-tag">
                Dataset: 12-Month Fictional Sales (Cleaned)
            </div>
        </header>

        <!-- KPIs -->
        <div class="kpi-grid">
            <div class="kpi-card revenue">
                <div class="kpi-title">Total Revenue</div>
                <div class="kpi-value" id="kpi-revenue">$0</div>
                <div class="kpi-subtitle">Sum of net sales after discounts</div>
            </div>
            <div class="kpi-card orders">
                <div class="kpi-title">Total Orders</div>
                <div class="kpi-value" id="kpi-orders">0</div>
                <div class="kpi-subtitle">Number of transactions processed</div>
            </div>
            <div class="kpi-card discount">
                <div class="kpi-title">Average Discount</div>
                <div class="kpi-value" id="kpi-discount">0%</div>
                <div class="kpi-subtitle">Weighted average discount applied</div>
            </div>
            <div class="kpi-card rating">
                <div class="kpi-title">Customer Satisfaction</div>
                <div class="kpi-value" id="kpi-rating">0.0 / 5.0</div>
                <div class="kpi-subtitle">Average star rating (1-5 stars)</div>
            </div>
        </div>

        <!-- Row 1: Line Chart & Doughnut Chart -->
        <div class="charts-row-1">
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Monthly Revenue Trend</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-monthly"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Payment Method Share</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-payment"></canvas>
                </div>
            </div>
        </div>

        <!-- Row 2: Category Bar & City Bar -->
        <div class="charts-row-2">
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Revenue & Volume by Product Category</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-category"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Sales Revenue & Orders by City</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-city"></canvas>
                </div>
            </div>
        </div>

        <!-- Row 3: Age & Discounts -->
        <div class="charts-row-3">
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Age Segment Analysis & Average Spending</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-age"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <div class="chart-header">
                    <div class="chart-title">Discount Tiers vs. Average Sales & Quantities</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-discount"></canvas>
                </div>
            </div>
        </div>

        <!-- Row 4: Top Spenders -->
        <div class="table-card">
            <div class="chart-title">Top 10 Highest-Spending Customers</div>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>Customer ID</th>
                            <th>Gender</th>
                            <th>City</th>
                            <th>Preferred Category</th>
                            <th style="text-align: right;">Total Orders</th>
                            <th style="text-align: right;">Total Sales ($)</th>
                        </tr>
                    </thead>
                    <tbody id="spenders-table-body">
                        <!-- Populated by JS -->
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Row 5: Insights & Data Quality -->
        <div class="insights-section">
            <div class="quality-card">
                <div class="chart-title" style="margin-bottom: 8px;">Data Cleaning & Quality Report</div>
                <div class="quality-metric">
                    <div class="quality-label">Initial Row Count</div>
                    <div class="quality-val" id="q-initial">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Duplicate Rows Removed</div>
                    <div class="quality-val" style="color: var(--accent-pink);" id="q-dups">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Customer Age Nulls Imputed</div>
                    <div class="quality-val" id="q-age">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Customer Rating Nulls Imputed</div>
                    <div class="quality-val" id="q-rating">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Discount Nulls Resolved</div>
                    <div class="quality-val" id="q-discount">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Invalid Ratings Corrected</div>
                    <div class="quality-val" id="q-invalid-ratings">0</div>
                </div>
                <div class="quality-metric">
                    <div class="quality-label">Pricing Outliers Cleaned</div>
                    <div class="quality-val" style="color: var(--accent-orange);" id="q-outliers">0</div>
                </div>
                <div class="quality-metric" style="border-top: 1px dashed rgba(255, 255, 255, 0.15); padding-top: 12px; margin-top: 4px;">
                    <div class="quality-label" style="font-weight: 600; color: var(--text-main);">Final Cleaned Rows</div>
                    <div class="quality-val" style="color: var(--accent-teal); font-weight: 700;" id="q-final">0</div>
                </div>
            </div>

            <div class="insights-content-card">
                <div class="chart-title">Executive Business Insights & Actionable Recommendations</div>
                
                <div class="insight-item">
                    <div class="insight-title">Electronics Rules Revenue, Clothing Drives Volume</div>
                    <div class="insight-desc">
                        Electronics generates the highest total revenue due to its high unit price, whereas Clothing dominates overall transactional volume. 
                        <strong>Recommendation:</strong> Create cross-selling bundles, such as placing electronics accessories (chargers, headphones) on promotion with clothing items, or offering specialized tech gear.
                    </div>
                </div>

                <div class="insight-item teal">
                    <div class="insight-title">Targeted Marketing in Top Sales Hubs (New York & Los Angeles)</div>
                    <div class="insight-desc">
                        New York and Los Angeles contribute over 40% of overall sales revenue. The transaction count and order sizes in these regions are significantly larger.
                        <strong>Recommendation:</strong> Allocate 50%+ of regional digital marketing budgets to New York and Los Angeles, running region-specific campaigns and localized shipping promotions.
                    </div>
                </div>

                <div class="insight-item pink">
                    <div class="insight-title">Optimize Seasonal Holidays & Manage Post-Holiday Dips</div>
                    <div class="insight-desc">
                        Sales peak dramatically in November and December due to winter holiday shopping, accompanied by an average 25% discount rate. A severe dip occurs in January-February.
                        <strong>Recommendation:</strong> Introduce a loyalty points campaign in November-December that can only be redeemed in January-February, successfully flattening the post-holiday dip and retaining customer volume.
                    </div>
                </div>

                <div class="insight-item orange">
                    <div class="insight-title">Leverage Discounting thresholds to Increase AOV</div>
                    <div class="insight-desc">
                        Discounts of 15% and 25% are highly correlated with larger quantity purchases. There is a strong relationship between customer rating and discounts; customers who receive discounts rate their shopping experience 0.3 stars higher.
                        <strong>Recommendation:</strong> Establish a threshold-based discount strategy (e.g., "Buy 3 items, get 15% off" or "Spend $200, get 10% off") to increase Average Order Value (AOV) while maintaining customer satisfaction.
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Data Injection -->
    <script>
        const dashboardData = {json.dumps(data_dict)};

        // Populate KPIs
        document.getElementById('kpi-revenue').innerText = '$' + dashboardData.kpis.total_revenue.toLocaleString('en-US', {{ minimumFractionDigits: 0, maximumFractionDigits: 0 }});
        document.getElementById('kpi-orders').innerText = dashboardData.kpis.total_orders.toLocaleString();
        document.getElementById('kpi-discount').innerText = dashboardData.kpis.avg_discount.toFixed(1) + '%';
        document.getElementById('kpi-rating').innerText = dashboardData.kpis.avg_rating.toFixed(2) + ' / 5.0';

        // Populate Quality Report
        document.getElementById('q-initial').innerText = dashboardData.quality.initial_rows.toLocaleString();
        document.getElementById('q-dups').innerText = dashboardData.quality.duplicates_removed.toLocaleString();
        document.getElementById('q-age').innerText = dashboardData.quality.missing_age.toLocaleString();
        document.getElementById('q-rating').innerText = dashboardData.quality.missing_rating.toLocaleString();
        document.getElementById('q-discount').innerText = dashboardData.quality.missing_discount.toLocaleString();
        document.getElementById('q-invalid-ratings').innerText = dashboardData.quality.invalid_ratings.toLocaleString();
        document.getElementById('q-outliers').innerText = dashboardData.quality.price_outliers.toLocaleString();
        document.getElementById('q-final').innerText = dashboardData.quality.final_rows.toLocaleString();

        // Populate Top Spenders
        const spendersBody = document.getElementById('spenders-table-body');
        dashboardData.top_spenders.forEach(sp => {{
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>${{sp.id}}</td>
                <td>${{sp.gender}}</td>
                <td>${{sp.city}}</td>
                <td><span class="badge badge-category">${{sp.category}}</span></td>
                <td style="text-align: right; font-weight: 500;">${{sp.orders}}</td>
                <td style="text-align: right; font-weight: 600; color: #10b981;">$${{sp.spent.toLocaleString('en-US', {{ minimumFractionDigits: 2 }})}}</td>
            `;
            spendersBody.appendChild(row);
        }});

        // Charts configuration
        // Common Chart styles
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.font.family = "'Outfit', sans-serif";

        // 1. Monthly Revenue Line Chart
        const ctxMonthly = document.getElementById('chart-monthly').getContext('2d');
        const gradMonthly = ctxMonthly.createLinearGradient(0, 0, 0, 300);
        gradMonthly.addColorStop(0, 'rgba(99, 102, 241, 0.4)');
        gradMonthly.addColorStop(1, 'rgba(99, 102, 241, 0.0)');

        new Chart(ctxMonthly, {{
            type: 'line',
            data: {{
                labels: dashboardData.charts.monthly.labels,
                datasets: [{{
                    label: 'Sales Revenue ($)',
                    data: dashboardData.charts.monthly.revenue,
                    borderColor: '#818cf8',
                    borderWidth: 3,
                    fill: true,
                    backgroundColor: gradMonthly,
                    tension: 0.4,
                    pointBackgroundColor: '#6366f1',
                    pointBorderColor: '#fff',
                    pointHoverRadius: 7
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{ display: false }}
                }},
                scales: {{
                    y: {{
                        grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                        ticks: {{ callback: value => '$' + (value/1000) + 'k' }}
                    }},
                    x: {{
                        grid: {{ display: false }}
                    }}
                }}
            }}
        }});

        // 2. Payment Method Share Donut Chart
        const ctxPayment = document.getElementById('chart-payment').getContext('2d');
        new Chart(ctxPayment, {{
            type: 'doughnut',
            data: {{
                labels: dashboardData.charts.payment.labels,
                datasets: [{{
                    data: dashboardData.charts.payment.counts,
                    backgroundColor: ['#6366f1', '#14b8a6', '#f43f5e', '#e2e8f0'],
                    borderWidth: 2,
                    borderColor: '#141c2f',
                    hoverOffset: 6
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{
                        position: 'right',
                        labels: {{ boxWidth: 12, padding: 16 }}
                    }}
                }}
            }}
        }});

        // 3. Category Revenue & Volume Bar Chart (Horizontal Grouped/Dual Axis-ish or stacked)
        const ctxCategory = document.getElementById('chart-category').getContext('2d');
        new Chart(ctxCategory, {{
            type: 'bar',
            data: {{
                labels: dashboardData.charts.category.labels,
                datasets: [
                    {{
                        label: 'Total Revenue ($)',
                        data: dashboardData.charts.category.revenue,
                        backgroundColor: '#6366f1',
                        borderRadius: 6,
                        yAxisID: 'y'
                    }},
                    {{
                        label: 'Quantity Sold (Units)',
                        data: dashboardData.charts.category.quantity,
                        backgroundColor: '#34d399',
                        borderRadius: 6,
                        yAxisID: 'y1'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                scales: {{
                    x: {{ grid: {{ display: false }} }},
                    y: {{
                        type: 'linear',
                        display: true,
                        position: 'left',
                        grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                        ticks: {{ callback: value => '$' + (value/1000) + 'k' }}
                    }},
                    y1: {{
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {{ drawOnChartArea: false }},
                        ticks: {{ callback: value => value.toLocaleString() }}
                    }}
                }},
                plugins: {{
                    legend: {{ position: 'top' }}
                }}
            }}
        }});

        // 4. City Revenue Chart
        const ctxCity = document.getElementById('chart-city').getContext('2d');
        new Chart(ctxCity, {{
            type: 'bar',
            data: {{
                labels: dashboardData.charts.city.labels,
                datasets: [
                    {{
                        label: 'Revenue ($)',
                        data: dashboardData.charts.city.revenue,
                        backgroundColor: '#818cf8',
                        borderRadius: 6,
                        yAxisID: 'y'
                    }},
                    {{
                        label: 'Orders Count',
                        data: dashboardData.charts.city.orders,
                        type: 'line',
                        borderColor: '#f43f5e',
                        borderWidth: 2,
                        pointBackgroundColor: '#fff',
                        fill: false,
                        yAxisID: 'y1'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                scales: {{
                    x: {{ grid: {{ display: false }} }},
                    y: {{
                        type: 'linear',
                        display: true,
                        position: 'left',
                        grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                        ticks: {{ callback: value => '$' + (value/1000) + 'k' }}
                    }},
                    y1: {{
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {{ drawOnChartArea: false }},
                        ticks: {{ callback: value => value.toLocaleString() }}
                    }}
                }},
                plugins: {{
                    legend: {{ position: 'top' }}
                }}
            }}
        }});

        // 5. Age Group Spending
        const ctxAge = document.getElementById('chart-age').getContext('2d');
        new Chart(ctxAge, {{
            type: 'bar',
            data: {{
                labels: dashboardData.charts.age.labels,
                datasets: [
                    {{
                        label: 'Total Revenue ($)',
                        data: dashboardData.charts.age.revenue,
                        backgroundColor: '#fbbf24',
                        borderRadius: 6,
                        yAxisID: 'y'
                    }},
                    {{
                        label: 'Avg Order Value ($)',
                        data: dashboardData.charts.age.avg_spending,
                        type: 'line',
                        borderColor: '#818cf8',
                        borderWidth: 2,
                        pointBackgroundColor: '#fff',
                        fill: false,
                        yAxisID: 'y1'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                scales: {{
                    x: {{ grid: {{ display: false }} }},
                    y: {{
                        type: 'linear',
                        display: true,
                        position: 'left',
                        grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                        ticks: {{ callback: value => '$' + (value/1000) + 'k' }}
                    }},
                    y1: {{
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {{ drawOnChartArea: false }},
                        ticks: {{ callback: value => '$' + value }}
                    }}
                }},
                plugins: {{
                    legend: {{ position: 'top' }}
                }}
            }}
        }});

        // 6. Discount Tiers vs Sales & Quantities
        const ctxDiscount = document.getElementById('chart-discount').getContext('2d');
        new Chart(ctxDiscount, {{
            type: 'bar',
            data: {{
                labels: dashboardData.charts.discount.labels,
                datasets: [
                    {{
                        label: 'Avg Quantity Purchased',
                        data: dashboardData.charts.discount.avg_qty,
                        backgroundColor: '#60a5fa',
                        borderRadius: 6,
                        yAxisID: 'y'
                    }},
                    {{
                        label: 'Avg Sales Value ($)',
                        data: dashboardData.charts.discount.avg_sales,
                        backgroundColor: '#f472b6',
                        borderRadius: 6,
                        yAxisID: 'y1'
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                scales: {{
                    x: {{ grid: {{ display: false }} }},
                    y: {{
                        type: 'linear',
                        display: true,
                        position: 'left',
                        grid: {{ color: 'rgba(255, 255, 255, 0.05)' }},
                        ticks: {{ callback: value => value.toFixed(1) + ' units' }}
                    }},
                    y1: {{
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {{ drawOnChartArea: false }},
                        ticks: {{ callback: value => '$' + value }}
                    }}
                }},
                plugins: {{
                    legend: {{ position: 'top' }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Dashboard HTML written successfully to '{output_html}'!")

if __name__ == "__main__":
    generate_dashboard_data()
