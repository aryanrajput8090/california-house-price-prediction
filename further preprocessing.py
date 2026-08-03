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
print(strat_test_set.head())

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
print(x)

#Other available strategies:

#"mean" – replaces with mean value

#"most_frequent" – for the most common value (can handle categorical)

#"constant" – fill with a fixed value using fill_value=...

