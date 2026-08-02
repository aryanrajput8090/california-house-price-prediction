import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("housing.csv")
print(df.head())
print(df.info())
print(df['ocean_proximity'].value_counts())
print(df.describe())

df.hist(bins= 50 , figsize=(20, 15))
plt.show()
