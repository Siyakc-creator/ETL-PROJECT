import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

def generate_retail_data(file_path="retail_sales_data.csv", num_records=8000, seed=42):
    # Set seeds for reproducibility
    np.random.seed(seed)
    random.seed(seed)

    print(f"Generating {num_records} synthetic retail sales records...")

    # Lists for choices
    genders = ["Male", "Female", "Other"]
    gender_weights = [0.48, 0.49, 0.03]

    cities = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix", "Philadelphia", "Miami", "Seattle", "Boston", "Denver"]
    city_weights = [0.25, 0.20, 0.15, 0.10, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03]

    categories = ["Electronics", "Clothing", "Home & Kitchen", "Beauty & Personal Care", "Sports & Outdoors"]
    
    products_by_category = {
        "Electronics": ["Smartphone", "Laptop", "Wireless Headphones", "Smartwatch", "Tablet"],
        "Clothing": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress"],
        "Home & Kitchen": ["Blender", "Coffee Maker", "Air Fryer", "Dinnerware Set", "Vacuum Cleaner"],
        "Beauty & Personal Care": ["Lipstick", "Moisturizer", "Perfume", "Shampoo", "Face Mask"],
        "Sports & Outdoors": ["Yoga Mat", "Water Bottle", "Dumbbells", "Backpack", "Tent"]
    }

    price_ranges = {
        "Electronics": (150.0, 1200.0),
        "Clothing": (15.0, 120.0),
        "Home & Kitchen": (25.0, 300.0),
        "Beauty & Personal Care": (10.0, 80.0),
        "Sports & Outdoors": (12.0, 250.0)
    }

    payment_methods = ["Credit Card", "PayPal", "Debit Card", "Cash"]
    payment_weights = [0.45, 0.25, 0.20, 0.10]

    # Generate customer base (1000 unique customers)
    num_customers = 1000
    customer_pool = []
    for i in range(num_customers):
        cust_id = f"CUST-{1000 + i}"
        age = int(np.random.normal(38, 12))  # Normal distribution around 38 years old
        age = max(18, min(75, age))          # Clip between 18 and 75
        gender = np.random.choice(genders, p=gender_weights)
        city = np.random.choice(cities, p=city_weights)
        
        # Add age correlation with preferences (e.g. younger prefer electronics, older prefer home & kitchen)
        if age < 30:
            category_prefs = [0.40, 0.25, 0.10, 0.15, 0.10] # high electronics
        elif age > 55:
            category_prefs = [0.15, 0.20, 0.35, 0.15, 0.15] # high home & kitchen
        else:
            category_prefs = [0.20, 0.20, 0.20, 0.20, 0.20] # balanced
            
        customer_pool.append({
            "Customer ID": cust_id,
            "Customer Age": age,
            "Gender": gender,
            "City": city,
            "Category Preferences": category_prefs
        })

    # Prepare order dates over 1 year (2025-07-21 to 2026-07-20)
    start_date = datetime(2025, 7, 21)
    end_date = datetime(2026, 7, 20)
    delta_days = (end_date - start_date).days

    data = []
    for i in range(num_records):
        order_id = f"ORD-{10000 + i}"
        
        # Determine order date based on seasonal probability (peaks in Nov-Dec, summer)
        day_offset = random.randint(0, delta_days)
        order_date = start_date + timedelta(days=day_offset)
        
        # Seasonality factors: Nov-Dec (holiday shopping), June-July (summer)
        month = order_date.month
        day_of_week = order_date.weekday() # 0 = Monday, 6 = Sunday
        
        # Higher weights on weekends (Friday, Saturday, Sunday)
        weekend_factor = 1.3 if day_of_week >= 4 else 1.0
        
        # Seasonality weights for monthly volume
        if month in [11, 12]:  # Holiday sales
            season_factor = 1.6
        elif month in [6, 7]:  # Summer sales
            season_factor = 1.2
        elif month in [1, 2]:  # Post-holiday dip
            season_factor = 0.7
        else:
            season_factor = 1.0

        # Select customer
        customer = random.choice(customer_pool)
        cust_id = customer["Customer ID"]
        cust_age = customer["Customer Age"]
        gender = customer["Gender"]
        city = customer["City"]
        cat_prefs = customer["Category Preferences"]

        # Select product category based on customer preference
        category = np.random.choice(categories, p=cat_prefs)
        product = random.choice(products_by_category[category])

        # Quantity purchased
        quantity = int(np.random.choice([1, 2, 3, 4, 5], p=[0.50, 0.25, 0.15, 0.07, 0.03]))

        # Unit price based on category
        min_p, max_p = price_ranges[category]
        unit_price = round(random.uniform(min_p, max_p), 2)

        # Discount base: higher in Nov/Dec, or for high quantities
        discount = 0.0
        if month in [11, 12]:
            discount = np.random.choice([0.10, 0.15, 0.20, 0.25, 0.30], p=[0.2, 0.3, 0.2, 0.2, 0.1])
        elif quantity >= 3:
            discount = np.random.choice([0.05, 0.10, 0.15], p=[0.4, 0.4, 0.2])
        else:
            # Baseline small discount chance
            discount = np.random.choice([0.0, 0.05, 0.10], p=[0.7, 0.2, 0.1])

        # Payment method
        payment = np.random.choice(payment_methods, p=payment_weights)

        # Rating: overall positive, but slightly lower if discount is 0 or if price is very high
        rating_mean = 4.2
        if discount == 0:
            rating_mean -= 0.2
        if unit_price > 500:
            rating_mean -= 0.1
        
        rating = int(np.clip(np.random.normal(rating_mean, 0.8), 1, 5))

        # Calculate Total Sales
        total_sales = round(quantity * unit_price * (1.0 - discount), 2)

        data.append({
            "Order ID": order_id,
            "Order Date": order_date.strftime("%Y-%m-%d"),
            "Customer ID": cust_id,
            "Customer Age": cust_age,
            "Gender": gender,
            "City": city,
            "Product Category": category,
            "Product Name": product,
            "Quantity Purchased": quantity,
            "Unit Price": unit_price,
            "Discount": discount,
            "Total Sales": total_sales,
            "Payment Method": payment,
            "Customer Rating": rating
        })

    df = pd.DataFrame(data)

    # ------------------ INJECT ANOMALIES ------------------
    print("Injecting missing values, duplicates, and outliers...")

    # 1. Missing Values (~5% in Customer Age, Customer Rating, Discount)
    age_null_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[age_null_indices, "Customer Age"] = np.nan

    rating_null_indices = np.random.choice(df.index, size=int(0.06 * len(df)), replace=False)
    df.loc[rating_null_indices, "Customer Rating"] = np.nan

    discount_null_indices = np.random.choice(df.index, size=int(0.04 * len(df)), replace=False)
    df.loc[discount_null_indices, "Discount"] = np.nan

    # 2. Duplicate Records (~2% duplicates)
    dup_indices = np.random.choice(df.index, size=int(0.02 * len(df)), replace=False)
    duplicates = df.loc[dup_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # 3. Outliers
    # Set extremely high Quantity Purchased for a few rows (~10 rows)
    outlier_qty_indices = np.random.choice(df.index, size=10, replace=False)
    df.loc[outlier_qty_indices, "Quantity Purchased"] = np.random.choice([40, 50, 75])
    df.loc[outlier_qty_indices, "Total Sales"] = round(
        df.loc[outlier_qty_indices, "Quantity Purchased"] * 
        df.loc[outlier_qty_indices, "Unit Price"] * 
        (1.0 - df.loc[outlier_qty_indices, "Discount"].fillna(0.0)), 2
    )

    # Set extremely high Unit Price for a few rows (~5 rows) e.g., T-shirt for $4999.99
    outlier_price_indices = np.random.choice(df.index, size=5, replace=False)
    df.loc[outlier_price_indices, "Unit Price"] = 4999.99
    df.loc[outlier_price_indices, "Total Sales"] = round(
        df.loc[outlier_price_indices, "Quantity Purchased"] * 
        df.loc[outlier_price_indices, "Unit Price"] * 
        (1.0 - df.loc[outlier_price_indices, "Discount"].fillna(0.0)), 2
    )

    # Set invalid Customer Rating for a few rows (~5 rows) e.g., 99 or -1
    outlier_rating_indices = np.random.choice(df.index, size=5, replace=False)
    df.loc[outlier_rating_indices, "Customer Rating"] = np.random.choice([-1, 99])

    # Shuffle dataset
    df = df.sample(frac=1.0).reset_index(drop=True)

    df.to_csv(file_path, index=False)
    print(f"Dataset successfully created and saved to '{file_path}'. Shape: {df.shape}")

if __name__ == "__main__":
    generate_retail_data()
