

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

iris = load_iris()
x = iris.data
y = iris.target

scaler = StandardScaler()
x = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

model = SVC(kernel='rbf')
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuray: ", accuracy_score(y_test, y_pred))


values = input(
    "Enter sepal length , sepal width , petal length , petal width: ")
user_flower = [[float(x) for x in values.split()]]

if len(user_flower[0]) != 4:
    print("Enter exaclty 4 values ")
    exit()


# new_flower = [[5.1, 3.5, 1.4, 0.2]]
user_flower_scaled = scaler.transform(user_flower)

prediction = model.predict(user_flower_scaled)
print("Prediction: ", iris.target_names[prediction])
