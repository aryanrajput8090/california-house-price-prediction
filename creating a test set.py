import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
df = pd.read_csv("housing.csv")
df['income_cat'] = pd.cut(df['median_income'], bins=[0., 1.5, 3.0, 4.5, 6., np.inf], labels=[1, 2, 3, 4, 5]) #pd.cut() function is used to segment and sort data values into bins. It is often used to transform continuous numerical variables into categorical variables. pd.cut(df['median_income'] , bins=[0. , 1.5 , 3.0 , 4.5, 6. , np.inf] , labels = [1, 2, 3, 4, 5]) will create a new column called 'income_cat' in the DataFrame df. This column will categorize the values in the 'median_income' column into five distinct categories based on the specified bins. The bins are defined as follows:

df['income_cat'].value_counts().sort_index().plot.bar(rot = 0 , figsize = (10,6) , grid = True )
plt.title("Income Category Distribution")
plt.xlabel("Income Category")
plt.ylabel("Number of Districts")
plt.show()

# print(df.head())
# print(df.info())
# print(df['ocean_proximity'].value_counts())
# print(df.describe())

# df.hist(bins= 50 , figsize=(20, 15))
# plt.show()

def shuffle_and_split_data(data, test_ratio):
    np.random.seed(42) # For reproducibility
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data) * test_ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices] , data.iloc[test_indices]

train_set , test_set = shuffle_and_split_data(df , 0.2)
print(f"train set size: {len(train_set)} , test set size: {len(test_set)}")
print(test_set.head())

split = StratifiedShuffleSplit(n_splits= 1 , test_size= 0.2 , random_state = 42)
for train_index , test_index in split.split(df , df['income_cat']):
    strat_train_set = df.loc[train_index]
    strat_test_set = df.loc[test_index]

print(f"strat_train_set size: {len(strat_train_set)} , strat_test_set size : {len(strat_test_set)}")
