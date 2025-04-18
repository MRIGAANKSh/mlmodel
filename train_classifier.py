import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


with open('./data.pickle', 'rb') as f:
    data_dict = pickle.load(f)


data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])


data_flattened = [np.array(d).flatten() for d in data]


data_flattened = np.asarray(data_flattened)


x_train, x_test, y_train, y_test = train_test_split(
    data_flattened, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Create and train the Random Forest model
model = RandomForestClassifier()
model.fit(x_train, y_train)

# Predict on the test set
y_predict = model.predict(x_test)

# Evaluate the model accuracy
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% of samples were classified correctly!')

# Save the trained model using pickle
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)
