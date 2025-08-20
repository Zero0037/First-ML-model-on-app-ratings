
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error

dataset = pd.read_csv('app_reviews.csv')

for col in ['Unnamed: 0', 'index']:
    if col in dataset.columns:
        dataset = dataset.drop([col])

dataset = dataset.dropna()

def version_to_num(version):
    version_in_num = ''
    for x in version:
        if x in ['1', '2', '3', '4', '5', '6', '7', '8', '9']:
            version_in_num += x
        else:
            continue
    return float(version_in_num)

dataset['app_version_num'] = dataset['app_version'].apply(version_to_num)

features = ['num_helpful_votes', 'user_age','app_version_num']
target = 'rating'

x = dataset[features].values
y = dataset[target].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

lg = LinearRegression()
lg.fit(x_train, y_train)

pred = lg.predict(x_test)

mse = mean_squared_error(y_test, pred)

print(f"mse: {mse}")

plt.figure()
plt.scatter(y_test, pred, alpha=0.4)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')
plt.xlabel('predicted rating')
plt.ylabel('actual rating')
plt.title('First')
plt.tight_layout()
plt.show()

