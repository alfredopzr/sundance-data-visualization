import pandas as pd
import numpy as np

# === File paths ===
input_file = "Global GDP Explorer 2025 (World Bank  UN Data).csv"
output_file = "Global_GDP_Explorer_2025_Clean.csv"

# === Load the dataset ===
df = pd.read_csv(input_file)

# === Helper function to clean numeric strings ===
def clean_numeric(series):
    return (
        series.astype(str)
        .str.replace(r'[\$,%,−,]', '', regex=True)  # remove $, %, commas, and unicode minus
        .str.replace(' ', '')
        .replace('', '0')
        .astype(float)
    )

# === Clean relevant columns ===
df["GDP (nominal, 2023)"] = clean_numeric(df["GDP (nominal, 2023)"])
df["GDP Growth"] = clean_numeric(df["GDP Growth"])
df["Population 2023"] = clean_numeric(df["Population 2023"])
df["GDP per capita"] = clean_numeric(df["GDP per capita"])
df["Share of World GDP"] = clean_numeric(df["Share of World GDP"])

# === Add helper columns for visualization ===
df["Population (millions)"] = df["Population 2023"] / 1_000_000
df["GDP per capita (log)"] = np.log(df["GDP per capita"].replace(0, np.nan))

# === Save cleaned dataset ===
df.to_csv(output_file, index=False)

print(f"✅ Enhanced cleaned dataset saved as: {output_file}")
print("Includes 'Population (millions)' and 'GDP per capita (log)' for better SandDance visualization.")
