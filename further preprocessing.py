import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from pandas.plotting import scatter_matrix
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
df.plot(kind = 'scatter' , x = 'longitude' , y = 'latitude' , alpha = 0.1 , figsize = (10, 6) , title = "Geographical Distribution of Districts" , grid = True , cmap = 'jet' , s = df['population']/100 , label = 'population' , c = df['median_house_value'] , colorbar = True)
#plt.show()

df.drop(labels = 'ocean_proximity' , inplace = True , axis = 1)
print(df.corr()['median_house_value'].sort_values(ascending = False))

attributes = ['median_house_value' , 'median_income' , 'total_rooms' , 'housing_median_age']
scatter_matrix(df[attributes] , figsize = (12 , 8) , alpha = 0.2 , grid = True)
plt.show()
