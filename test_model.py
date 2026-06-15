import pickle
import numpy as np


# Load trained model
with open(
    "model/iris_model.pkl",
    "rb"
) as file:
    model = pickle.load(file)


print("Iris Flower Classification System")
print("--------------------------------")


# User input
sepal_length = float(input("Enter Sepal Length: "))
sepal_width = float(input("Enter Sepal Width: "))
petal_length = float(input("Enter Petal Length: "))
petal_width = float(input("Enter Petal Width: "))


sample = np.array(
    [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]
)


prediction = model.predict(sample)


if prediction[0] == 0:
    result = "Iris-setosa"

elif prediction[0] == 1:
    result = "Iris-versicolor"

else:
    result = "Iris-virginica"


print("\nPredicted Flower Species:")
print(result)