 import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from pandas.plotting import scatter_matrix
from sklearn.impute import SimpleImputer
df = pd.read_csv("housing.csv")
df['income_cat'] = pd.cut(df['median_income'], bins=[0., 1.5, 3.0, 4.5, 6., np.inf], labels=[1, 2, 3, 4, 5])  
 
split = StratifiedShuffleSplit(n_splits= 1 , test_size= 0.2 , random_state = 42)
for train_index , test_index in split.split(df , df['income_cat']):
    strat_train_set = df.loc[train_index]
    strat_test_set = df.loc[test_index]

print(f"strat_train_set size: {len(strat_train_set)} , strat_test_set size : {len(strat_test_set)}")
#print(strat_test_set.head())

# lets remove the income_cat attribute so the data is back to its original state

for sett in (strat_train_set , strat_test_set):
    sett.drop("income_cat" , axis = 1 , inplace =True)

#print(strat_train_set.head())
df = strat_train_set.copy()

#further preprocessing
#print(df)

housing = strat_train_set.drop("median_house_value" , axis = 1)
housing_labels = strat_train_set["median_house_value"].copy()

imputer = SimpleImputer(strategy="median")
housing_num = housing.select_dtypes(include = [np.number])

imputer.fit(housing_num)
imputer.statistics_

x = imputer.transform(housing_num)
#print(x)

#Other available strategies:

#"mean" – replaces with mean value

#"most_frequent" – for the most common value (can handle categorical)

#"constant" – fill with a fixed value using fill_value=...

housing = pd.DataFrame(x , columns = housing_num.columns , index = list(housing.index.values))
housing['ocean_proximity'] = df['ocean_proximity']
print(housing.head())

set(housing['ocean_proximity'])
housing = housing['ocean_proximity']


from sklearn.preprocessing import OrdinalEncoder

ordinal_encoder = OrdinalEncoder()
housing_cat =ordinal_encoder.fit_transform(housing)
housing_cat = pd.DataFrame(housing_cat , columns = housing.columns , index = housing.index.values)
print(housing_cat.head()) # this is called ordinal encoding, it is used to convert categorical attributes into numerical values. Each unique category is assigned a unique integer value. However, this method may introduce an ordinal relationship between categories that may not exist in reality.so we dont use this method for categorical attributes that do not have a natural order. For example, the ocean_proximity attribute does not have a natural order, so we should not use ordinal encoding for this attribute. Instead, we can use one-hot encoding, which creates a new binary column for each category.

#one hot encoding

from sklearn.preprocessing import OneHotEncoder
onehot_encoder = OneHotEncoder()
housing_cat_1hot = onehot_encoder.fit_transform(housing)
housing_cat_1hot = pd.DataFrame(housing_cat_1hot.toarray(), columns = housing.columns , index = housing.index.values)



df = pd.concat([df , housing_cat_1hot] , axis = 1)
df = df.drop('ocean_proximity' , axis = 1)

#feature scaling

#min-max scaling

from sklearn.preprocessing import MinMaxScaler
minmax_scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled = minmax_scaler.fit_transform(df)
df_scaled = pd.DataFrame(df_scaled , columns = df.columns , index = df.index.values)

#minmax scaling is sensitive to outliers, so we can use standardization instead

from sklearn.preprocessing import StandardScaler
standard_scaler = StandardScaler()
df_scaled = standard_scaler.fit_transform(df)
df_scaled = pd.DataFrame(df_scaled , columns = df.columns , index = df.index.values)