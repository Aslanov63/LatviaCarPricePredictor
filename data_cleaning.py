from datetime import datetime
import numpy as np
import pandas as pd

current_year = datetime.now().year
# READ DATA
df = pd.read_csv('data/cars_data_raw.csv')

# 1. FORMATTING THE PRICE COLUMN
df['price'] = (
    df['price']
    .astype(str)
    .str.replace('€', '', regex=False)
    .str.replace('EUR', '', case=False, regex=False)
    .str.replace(' ', '', regex=False)
    .str.replace(r'\D', '', regex=True)
)
df['price'] = df['price'].replace(
    '', np.nan
)  # If after alteration some of the cells became empty, turn tp NAN
df = df.dropna(subset=['price'])  # remove defected raws
df['price'] = (
    df['price'].astype(int)
)  # turn all the column to normal formant (сделали раньше, чтобы фильтры работали)


# 2. FORMATTING THE YEAR COLUMN & AGE
# It is easier for the model to recognize an age, rather than production year
df['age'] = current_year - df['year']


# 3. MILEAGE FILTERING
df = df.dropna(subset=['mileage'])
df['mileage'] = (
    df['mileage']
    .astype(str)
    .str.replace(' ', '', regex=False)
    .str.replace(r'\D', '', regex=True)
)


#4. BODY TYPE FILTERING
#some null values are actually vans that are crucial part of our sample, lets save them from deletion
df['body_type'] = df['body_type'].fillna('')
minibus_mask = (df['body_type'] == '-') & (
    df['model']
    .str.lower()
    .str.contains('transit|sprinter|crafter|ducato|transporter|kangoo|master|jumper|boxer|movano', na=False)

)
df.loc[minibus_mask, 'body_type'] = 'minibus'
#same for vans
van_mask = (df['body_type'] == '-') & (
    df['model']
    .str.lower()
    .str.contains('doblo|caddy|berlingo|vivaro|trafic|partner|t4|t5|proace|viano|expert|combo|t6|tourneo|scudo|vito|v250|express|citan|dokker|nv200|bipper|rifter|hiace', na=False)

)
df.loc[van_mask, 'body_type'] = 'miniven'
# delete null
df = df[~df['body_type'].isin(['-', ''])]
#Because SS com is in latvian, but our database is in english, we need to translate classifications
df['body_type'] = df['body_type'].replace(
    {
        'miniven': 'van',
        'jeep': 'suv'

    }

)

#5 MODEL EDITING
#some rare models can break our system, so if there are less than 5 instances of particular model, the model becomes other
model_counts = df['model'].value_counts()
frequent_models = model_counts[model_counts >= 5].index
df = df[df['model'].isin(frequent_models)]


# 7.TRANSMISSION (ПЕРЕНЕСЛИ ВЫШЕ, ЧТОБЫ СПЕРВА ОЧИСТИТЬ И СКЛЕИТЬ ДУБЛИКАТЫ)
# --- GEARBOX CLEANING & SPLITTING ---
df['transmission'] = (
    df['transmission'].astype(str).str.lower().str.strip()
)
# 1. Extract number of gears into a new column, if no number -> NaN
df['gears'] = df['transmission'].astype(str).str.extract(r'(\d+)').astype(float)


df['transmission'] = df['transmission'].str.replace(r'speeds?', '', case=False, regex=True)
df['transmission'] = df['transmission'].str.replace(r'[\-\(\)]', '', regex=True).str.strip()

# 2. Remove digits and extra symbols from transmission string to leave only text type
df['transmission'] = df['transmission'].astype(str).str.replace(r'\d+', '', regex=True).str.strip()

# Принудительно мапим всё к двум чистым значениям, чтобы убрать разные ручные дубликаты
df.loc[df['transmission'].str.contains('auto|akpp|tip|var|rob', na=False), 'transmission'] = 'automatic'
df.loc[df['transmission'].str.contains('man|mex', na=False), 'transmission'] = 'manual'

df['gears'] = df['gears'].fillna(-1).astype(int)


#6 ELECTIC CARS
#Rows with null engine volume are actually electric cars,lets add it to fuel column
electric_mask = (
    df['transmission'].isna()
    | (df['transmission'] == 0)
    | (df['model'].str.lower().isin(['e tron'] ))
    | (df['model'].str.lower().isin(['i3']))
    | (df['model'].str.lower().isin(['c1'])) & (
    df['engine_volume'] == 0)
    | (df['model'].str.lower().isin(['c2'])) & (
            df['engine_volume'].isna())
    | (df['model'].str.lower().isin(['c3'])) & (
        df['engine_volume'].isna())
    | (df['model'].str.lower().isin(['c4'])) & (
        df['engine_volume'].isna())

    | (df['fuel'].str.lower().isin(['electric']))
)

df.loc[electric_mask, 'engine_volume'] = -1

#Gearbox is also null, lets fix it
df.loc[electric_mask, 'transmission'] = 'automatic'

#same for fuel
df.loc[electric_mask, 'gears'] = 1
df.loc[electric_mask, 'fuel'] = "electric"


df.loc[df['fuel'].str.lower() == 'electric', 'gears'] = -1

#8. 3Z RULE FOR PRICE
price_mean = df['price'].mean()
price_std = df['price'].std()
df = df[
    (df['price'] >= price_mean - 3 * price_std)
    & (df['price'] <= price_mean + 3 * price_std)
]

# 3 SIGMA RULE FOR MILAGE and price
df['mileage']=df['mileage'].astype(int)
df['price']=df['price'].astype(int)

mileage_mean = df['mileage'].mean()
mileage_std = df['mileage'].std()
df = df[
    (df['mileage'] >= mileage_mean - 3 * mileage_std)
    & (df['mileage'] <= mileage_mean + 3 * mileage_std)
]


#also, lets covert all number lines into floating point variables and clean numeric variables from nan


numeric_cols = ['age', 'mileage', 'engine_volume', 'gears']
for col in numeric_cols:
  if col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=numeric_cols)

# FINAL 1. FILTERING AND SAVING
df_cleaned = df[
    (df['price'] >= 800)
    & (df['price'] <= 1000000)
    & (df['year'] >= 1990)
    & (df['year'] <= current_year)
].copy()

df_cleaned.to_csv('cars_cleaned.csv', index=False)

