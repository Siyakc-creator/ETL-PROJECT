import json
import os

def create_notebook():
    notebook_path = "eda_analysis.ipynb"
    print(f"Creating Jupyter Notebook '{notebook_path}'...")

    # Define cells
    cells = []

    # Cell 1: Markdown Title
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Retail Sales Exploratory Data Analysis (EDA)\n",
            "\n",
            "This notebook contains a comprehensive Exploratory Data Analysis (EDA) of retail sales data to understand customer purchasing behavior, product performance, and sales trends. \n",
            "\n",
            "### Objectives:\n",
            "1. **Data Cleaning**: Identify and handle missing values, duplicates, and outliers.\n",
            "2. **Product Performance**: Identify product categories generating the highest revenue.\n",
            "3. **Geographic Distribution**: Find the cities with the highest sales and order volume.\n",
            "4. **Temporal Trends**: Analyze monthly and seasonal sales trends.\n",
            "5. **Discount Effects**: Evaluate how discounts affect sales and quantities purchased.\n",
            "6. **Payment Preferences**: Determine the most popular payment methods.\n",
            "7. **Demographics vs. Spending**: Analyze the relationship between customer age/gender and purchasing power.\n",
            "8. **High Spenders**: Identify the highest-spending customers.\n",
            "9. **Business Recommendations**: Provide actionable insights based on data analysis."
        ]
    })

    # Cell 2: Setup Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Set plotting aesthetics\n",
            "sns.set_theme(style=\"whitegrid\")\n",
            "plt.rcParams[\"figure.figsize\"] = (12, 6)\n",
            "plt.rcParams[\"font.size\"] = 12\n",
            "plt.rcParams[\"axes.labelsize\"] = 14\n",
            "plt.rcParams[\"axes.titlesize\"] = 16\n",
            "plt.rcParams[\"xtick.labelsize\"] = 12\n",
            "plt.rcParams[\"ytick.labelsize\"] = 12\n",
            "palette = sns.color_palette(\"viridis\", 6)\n",
            "\n",
            "# Create a directory for saving plots if it doesn't exist\n",
            "os.makedirs(\"plots\", exist_ok=True)\n",
            "print(\"Libraries loaded and environment configured.\")"
        ]
    })

    # Cell 3: Markdown Section
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Data Loading & Inspection"
        ]
    })

    # Cell 4: Load Data Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the generated dataset\n",
            "df_raw = pd.read_csv(\"retail_sales_data.csv\")\n",
            "\n",
            "# Inspect initial rows and structure\n",
            "print(f\"Raw dataset shape: {df_raw.shape}\")\n",
            "df_raw.head()"
        ]
    })

    # Cell 5: Inspect Data Types
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Show data types and summary info\n",
            "df_raw.info()"
        ]
    })

    # Cell 6: Markdown Section
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Data Cleaning\n",
            "\n",
            "We will identify and clean three main types of data quality issues:\n",
            "1. **Duplicate Records**\n",
            "2. **Missing Values**\n",
            "3. **Outliers & Anomalies**"
        ]
    })

    # Cell 7: Check Duplicates Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2.1 Handle Duplicate Records\n",
            "num_duplicates = df_raw.duplicated().sum()\n",
            "print(f\"Number of duplicate records: {num_duplicates}\")\n",
            "\n",
            "# Remove duplicates\n",
            "df_cleaned = df_raw.drop_duplicates()\n",
            "print(f\"Shape after removing duplicates: {df_cleaned.shape}\")"
        ]
    })

    # Cell 8: Check Missing Values Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2.2 Handle Missing Values\n",
            "missing_values = df_cleaned.isnull().sum()\n",
            "print(\"Missing values per column:\")\n",
            "print(missing_values[missing_values > 0])\n",
            "\n",
            "# Copy dataframe to make clean updates\n",
            "df_cleaned = df_cleaned.copy()\n",
            "\n",
            "# Impute missing Customer Age with median age\n",
            "median_age = df_cleaned[\"Customer Age\"].median()\n",
            "df_cleaned[\"Customer Age\"] = df_cleaned[\"Customer Age\"].fillna(median_age)\n",
            "\n",
            "# Impute missing Discount with 0.0 (representing no discount)\n",
            "df_cleaned[\"Discount\"] = df_cleaned[\"Discount\"].fillna(0.0)\n",
            "\n",
            "# Impute missing Customer Rating with median rating\n",
            "median_rating = df_cleaned[\"Customer Rating\"].median()\n",
            "df_cleaned[\"Customer Rating\"] = df_cleaned[\"Customer Rating\"].fillna(median_rating)\n",
            "\n",
            "print(f\"\\nRemaining missing values: {df_cleaned.isnull().sum().sum()}\")"
        ]
    })

    # Cell 9: Check Outliers Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2.3 Handle Outliers & Anomalies\n",
            "\n",
            "# Check 2.3.1: Invalid Ratings (ratings must be between 1 and 5)\n",
            "invalid_ratings = df_cleaned[(df_cleaned[\"Customer Rating\"] < 1) | (df_cleaned[\"Customer Rating\"] > 5)]\n",
            "print(f\"Number of records with invalid ratings: {len(invalid_ratings)}\")\n",
            "if len(invalid_ratings) > 0:\n",
            "    print(invalid_ratings[[\"Order ID\", \"Customer Rating\"]])\n",
            "    # Correct invalid ratings by replacing them with the median rating\n",
            "    df_cleaned.loc[(df_cleaned[\"Customer Rating\"] < 1) | (df_cleaned[\"Customer Rating\"] > 5), \"Customer Rating\"] = median_rating\n",
            "\n",
            "# Check 2.3.2: Extremely High Unit Price outliers (e.g. $4999.99 for clothes/beauty)\n",
            "# We will look at products that cost way above normal limits. Let's group by category and check maximum price.\n",
            "print(\"\\nMax unit prices per category before cleaning:\")\n",
            "print(df_cleaned.groupby(\"Product Category\")[\"Unit Price\"].max())\n",
            "\n",
            "# Identify outliers where Unit Price > 1500 (e.g., $4999.99 outliers)\n",
            "price_outliers = df_cleaned[df_cleaned[\"Unit Price\"] > 1500]\n",
            "print(f\"\\nNumber of Unit Price outliers: {len(price_outliers)}\")\n",
            "if len(price_outliers) > 0:\n",
            "    # Find the median price for each category\n",
            "    category_medians = df_cleaned.groupby(\"Product Category\")[\"Unit Price\"].median()\n",
            "    \n",
            "    # For outliers, replace with category median\n",
            "    for idx, row in price_outliers.iterrows():\n",
            "        cat = row[\"Product Category\"]\n",
            "        median_p = category_medians[cat]\n",
            "        df_cleaned.loc[idx, \"Unit Price\"] = median_p\n",
            "        # Recalculate Total Sales since unit price changed!\n",
            "        df_cleaned.loc[idx, \"Total Sales\"] = round(\n",
            "            df_cleaned.loc[idx, \"Quantity Purchased\"] * median_p * (1.0 - df_cleaned.loc[idx, \"Discount\"]), 2\n",
            "        )\n",
            "    print(\"Unit Price outliers cleaned and Total Sales recalculated.\")\n",
            "\n",
            "# Check 2.3.3: Extreme quantities purchased (outliers like 40, 50, 75)\n",
            "qty_outliers = df_cleaned[df_cleaned[\"Quantity Purchased\"] > 10]\n",
            "print(f\"\\nNumber of high-quantity purchases (>10 units): {len(qty_outliers)}\")\n",
            "print(qty_outliers[[\"Order ID\", \"Product Name\", \"Quantity Purchased\", \"Total Sales\"]].head())\n",
            "print(\"Note: High quantities are kept as valid bulk/wholesale purchases but will be treated as outliers in statistical modeling.\")"
        ]
    })

    # Cell 10: Markdown Section
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Exploratory Data Analysis & Insights\n",
            "\n",
            "Now that our dataset is clean, we will answer each business question in detail."
        ]
    })

    # Cell 11: Q1: Revenue by Product Category Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q1: Which product categories generate the highest revenue?\n",
            "category_sales = df_cleaned.groupby(\"Product Category\").agg(\n",
            "    Total_Revenue=(\"Total Sales\", \"sum\"),\n",
            "    Total_Quantity=(\"Quantity Purchased\", \"sum\"),\n",
            "    Avg_Unit_Price=(\"Unit Price\", \"mean\"),\n",
            "    Order_Count=(\"Order ID\", \"count\")\n",
            ").sort_values(by=\"Total_Revenue\", ascending=False).reset_index()\n",
            "\n",
            "print(\"Product Category Performance Summary:\")\n",
            "print(category_sales)\n",
            "\n",
            "# Visualization\n",
            "plt.figure(figsize=(10, 6))\n",
            "ax = sns.barplot(x=\"Total_Revenue\", y=\"Product Category\", data=category_sales, palette=\"viridis\")\n",
            "plt.title(\"Revenue generated by Product Category\", pad=20)\n",
            "plt.xlabel(\"Total Sales ($)\")\n",
            "plt.ylabel(\"Product Category\")\n",
            "\n",
            "# Add labels to the bar charts\n",
            "for container in ax.containers:\n",
            "    ax.bar_label(container, fmt=\"$%1.0f\", padding=5)\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(\"plots/q1_revenue_by_category.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 12: Q2: Sales by City Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q2: Which cities have the most sales?\n",
            "city_sales = df_cleaned.groupby(\"City\").agg(\n",
            "    Total_Sales=(\"Total Sales\", \"sum\"),\n",
            "    Order_Count=(\"Order ID\", \"count\")\n",
            ").sort_values(by=\"Total_Sales\", ascending=False).reset_index()\n",
            "\n",
            "print(\"Top Cities by Sales Revenue:\")\n",
            "print(city_sales)\n",
            "\n",
            "# Visualization (Top Cities by Revenue)\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 7))\n",
            "\n",
            "# Sales Chart\n",
            "sns.barplot(x=\"Total_Sales\", y=\"City\", data=city_sales, ax=axes[0], palette=\"mako\")\n",
            "axes[0].set_title(\"Total Sales Revenue by City\")\n",
            "axes[0].set_xlabel(\"Total Sales ($)\")\n",
            "axes[0].set_ylabel(\"City\")\n",
            "\n",
            "# Order Volume Chart\n",
            "sns.barplot(x=\"Order_Count\", y=\"City\", data=city_sales, ax=axes[1], palette=\"mako\")\n",
            "axes[1].set_title(\"Order Volume by City\")\n",
            "axes[1].set_xlabel(\"Number of Orders\")\n",
            "axes[1].set_ylabel(\"\")\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(\"plots/q2_sales_by_city.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 13: Q3: Temporal Sales Trends Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q3: What are the monthly and seasonal sales trends?\n",
            "df_cleaned[\"Order Date\"] = pd.to_datetime(df_cleaned[\"Order Date\"])\n",
            "df_cleaned[\"YearMonth\"] = df_cleaned[\"Order Date\"].dt.to_period(\"M\")\n",
            "df_cleaned[\"MonthName\"] = df_cleaned[\"Order Date\"].dt.strftime(\"%B\")\n",
            "df_cleaned[\"MonthNum\"] = df_cleaned[\"Order Date\"].dt.month\n",
            "\n",
            "# Define Season helper\n",
            "def get_season(month):\n",
            "    if month in [12, 1, 2]:\n",
            "        return \"Winter\"\n",
            "    elif month in [3, 4, 5]:\n",
            "        return \"Spring\"\n",
            "    elif month in [6, 7, 8]:\n",
            "        return \"Summer\"\n",
            "    else:\n",
            "        return \"Autumn\"\n",
            "\n",
            "df_cleaned[\"Season\"] = df_cleaned[\"MonthNum\"].apply(get_season)\n",
            "\n",
            "# Monthly Sales trend\n",
            "monthly_sales = df_cleaned.groupby(\"YearMonth\")[\"Total Sales\"].sum().reset_index()\n",
            "monthly_sales[\"YearMonth\"] = monthly_sales[\"YearMonth\"].astype(str)\n",
            "\n",
            "# Seasonal Sales trend\n",
            "seasonal_sales = df_cleaned.groupby(\"Season\")[\"Total Sales\"].sum().reindex([\"Spring\", \"Summer\", \"Autumn\", \"Winter\"]).reset_index()\n",
            "\n",
            "print(\"Monthly Sales Revenue:\")\n",
            "print(monthly_sales.head(3))\n",
            "print(\"\\nSeasonal Sales Revenue:\")\n",
            "print(seasonal_sales)\n",
            "\n",
            "# Visualization\n",
            "fig, axes = plt.subplots(2, 1, figsize=(14, 10))\n",
            "\n",
            "# Monthly Trend Chart\n",
            "sns.lineplot(x=\"YearMonth\", y=\"Total Sales\", data=monthly_sales, marker=\"o\", color=\"#1b9e77\", linewidth=2.5, ax=axes[0])\n",
            "axes[0].set_title(\"Monthly Sales Trend Over the Year\")\n",
            "axes[0].set_xlabel(\"Year-Month\")\n",
            "axes[0].set_ylabel(\"Total Sales ($)\")\n",
            "axes[0].tick_params(axis='x', rotation=45)\n",
            "\n",
            "# Seasonal Trend Chart\n",
            "sns.barplot(x=\"Season\", y=\"Total Sales\", data=seasonal_sales, palette=\"plasma\", ax=axes[1])\n",
            "axes[1].set_title(\"Sales Performance by Season\")\n",
            "axes[1].set_xlabel(\"Season\")\n",
            "axes[1].set_ylabel(\"Total Sales ($)\")\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(\"plots/q3_sales_trends.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 14: Q4: Discount Effects Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q4: How do discounts affect sales?\n",
            "# Group by Discount Tiers to examine impacts on Average Quantity and Sales\n",
            "discount_effect = df_cleaned.groupby(\"Discount\").agg(\n",
            "    Avg_Quantity=(\"Quantity Purchased\", \"mean\"),\n",
            "    Avg_Sales=(\"Total Sales\", \"mean\"),\n",
            "    Transaction_Count=(\"Order ID\", \"count\")\n",
            ").reset_index()\n",
            "\n",
            "print(\"Impact of Discount Tiers:\")\n",
            "print(discount_effect)\n",
            "\n",
            "# Calculate correlation\n",
            "corr_discount_qty = df_cleaned[\"Discount\"].corr(df_cleaned[\"Quantity Purchased\"])\n",
            "corr_discount_sales = df_cleaned[\"Discount\"].corr(df_cleaned[\"Total Sales\"])\n",
            "print(f\"\\nCorrelation between Discount and Quantity Purchased: {corr_discount_qty:.3f}\")\n",
            "print(f\"Correlation between Discount and Total Sales: {corr_discount_sales:.3f}\")\n",
            "\n",
            "# Visualization\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
            "\n",
            "# Discount vs Quantity\n",
            "sns.barplot(x=\"Discount\", y=\"Avg_Quantity\", data=discount_effect, palette=\"crest\", ax=axes[0])\n",
            "axes[0].set_title(\"Average Quantity Purchased by Discount Rate\")\n",
            "axes[0].set_xlabel(\"Discount Rate (0.0 = 0%, 0.3 = 30%)\")\n",
            "axes[0].set_ylabel(\"Avg Quantity Units\")\n",
            "\n",
            "# Discount vs Average Sales\n",
            "sns.barplot(x=\"Discount\", y=\"Avg_Sales\", data=discount_effect, palette=\"crest\", ax=axes[1])\n",
            "axes[1].set_title(\"Average Transaction Value by Discount Rate\")\n",
            "axes[1].set_xlabel(\"Discount Rate (0.0 = 0%, 0.3 = 30%)\")\n",
            "axes[1].set_ylabel(\"Avg Sales Value ($)\")\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(\"plots/q4_discount_effects.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 15: Q5: Payment Methods Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q5: Which payment methods are most commonly used?\n",
            "payment_counts = df_cleaned[\"Payment Method\"].value_counts().reset_index()\n",
            "payment_counts.columns = [\"Payment Method\", \"Transactions\"]\n",
            "payment_counts[\"Percentage\"] = (payment_counts[\"Transactions\"] / payment_counts[\"Transactions\"].sum()) * 100\n",
            "\n",
            "print(\"Payment Method Distribution:\")\n",
            "print(payment_counts)\n",
            "\n",
            "# Visualization (Donut Chart)\n",
            "plt.figure(figsize=(8, 8))\n",
            "colors = [\"#3182bd\", \"#9ecae1\", \"#deebf7\", \"#e6550d\"]\n",
            "plt.pie(payment_counts[\"Transactions\"], labels=payment_counts[\"Payment Method\"], autopct=\"%1.1f%%\", \n",
            "        startangle=140, colors=sns.color_palette(\"pastel\"), wedgeprops=dict(width=0.4, edgecolor='w'))\n",
            "plt.title(\"Transactions by Payment Method\", pad=20)\n",
            "\n",
            "plt.savefig(\"plots/q5_payment_methods.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 16: Q7: Customer Age vs Spending Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q7: Is there any relationship between customer age and spending?\n",
            "# 7.1 Calculate overall age correlation\n",
            "age_sales_corr = df_cleaned[\"Customer Age\"].corr(df_cleaned[\"Total Sales\"])\n",
            "print(f\"Pearson correlation coefficient between Age and Spending: {age_sales_corr:.4f}\")\n",
            "\n",
            "# 7.2 Segment ages into bins\n",
            "age_bins = [18, 25, 35, 45, 55, 65, 75]\n",
            "age_labels = [\"18-25\", \"26-35\", \"36-45\", \"46-55\", \"56-65\", \"66-75\"]\n",
            "df_cleaned[\"AgeGroup\"] = pd.cut(df_cleaned[\"Customer Age\"], bins=age_bins, labels=age_labels, include_lowest=True)\n",
            "\n",
            "age_group_spending = df_cleaned.groupby(\"AgeGroup\").agg(\n",
            "    Total_Spending=(\"Total Sales\", \"sum\"),\n",
            "    Avg_Spending=(\"Total Sales\", \"mean\"),\n",
            "    Order_Count=(\"Order ID\", \"count\")\n",
            ").reset_index()\n",
            "\n",
            "print(\"\\nSpending Metrics by Age Group:\")\n",
            "print(age_group_spending)\n",
            "\n",
            "# 7.3 Category preferences by Age Group\n",
            "age_cat_spending = df_cleaned.groupby([\"AgeGroup\", \"Product Category\"])[\"Total Sales\"].sum().unstack().fillna(0)\n",
            "print(\"\\nCategory-wise Revenue by Age Group:\")\n",
            "print(age_cat_spending)\n",
            "\n",
            "# Visualizations\n",
            "fig, axes = plt.subplots(1, 2, figsize=(18, 7))\n",
            "\n",
            "# Chart 1: Average Spending by Age Group\n",
            "sns.barplot(x=\"AgeGroup\", y=\"Avg_Spending\", data=age_group_spending, palette=\"autumn\", ax=axes[0])\n",
            "axes[0].set_title(\"Average Transaction Spending by Age Group\")\n",
            "axes[0].set_xlabel(\"Age Group\")\n",
            "axes[0].set_ylabel(\"Average Sales ($)\")\n",
            "\n",
            "# Chart 2: Category Preference Stacked Bar by Age Group\n",
            "age_cat_spending.plot(kind=\"bar\", stacked=True, colormap=\"viridis\", ax=axes[1])\n",
            "axes[1].set_title(\"Product Category Revenue Share by Age Group\")\n",
            "axes[1].set_xlabel(\"Age Group\")\n",
            "axes[1].set_ylabel(\"Total Sales Revenue ($)\")\n",
            "axes[1].legend(title=\"Product Category\", bbox_to_anchor=(1.05, 1), loc='upper left')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.savefig(\"plots/q7_age_vs_spending.png\", dpi=300)\n",
            "plt.show()"
        ]
    })

    # Cell 17: Q8: Highest Spenders Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Q8: Which customers are the highest spenders?\n",
            "customer_spending = df_cleaned.groupby([\"Customer ID\", \"Gender\", \"City\"]).agg(\n",
            "    Total_Spent=(\"Total Sales\", \"sum\"),\n",
            "    Orders=(\"Order ID\", \"count\"),\n",
            "    Avg_Order_Value=(\"Total Sales\", \"mean\"),\n",
            "    Preferred_Category=(\"Product Category\", lambda x: x.value_counts().index[0])\n",
            ").sort_values(by=\"Total_Spent\", ascending=False).reset_index().head(10)\n",
            "\n",
            "print(\"Top 10 Highest Spending Customers:\")\n",
            "print(customer_spending)\n",
            "\n",
            "# Save top spenders to csv for business reports\n",
            "customer_spending.to_csv(\"top_spenders.csv\", index=False)\n",
            "print(\"\\nTop 10 Spenders exported to 'top_spenders.csv'.\")"
        ]
    })

    # Cell 18: Summary of Data Quality check
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Recap: Data Quality Diagnostics (Q6: Missing values, duplicates, outliers)\n",
            "print(\"=================== DATA DICTIONARY DIAGNOSTICS ===================\")\n",
            "print(f\"Initial raw record count (with duplicates): {len(df_raw)}\")\n",
            "print(f\"Duplicates identified and removed: {num_duplicates}\")\n",
            "print(f\"Customer Age missing values imputed: {missing_values['Customer Age']}\")\n",
            "print(f\"Customer Rating missing values imputed: {missing_values['Customer Rating']}\")\n",
            "print(f\"Discount missing values imputed (set to 0.0): {missing_values['Discount']}\")\n",
            "print(f\"Invalid rating records corrected: {len(invalid_ratings)}\")\n",
            "print(f\"Pricing outliers corrected: {len(price_outliers)}\")\n",
            "print(f\"Cleaned dataset size: {len(df_cleaned)}\")\n",
            "print(f\"Cleaned dataset shape: {df_cleaned.shape}\")"
        ]
    })

    # Save to file
    notebook_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2)

    print(f"Jupyter Notebook '{notebook_path}' written successfully!")

if __name__ == "__main__":
    create_notebook()
