#We have so many categorical variables,so lets use leader of the trees CatBoost for this project.
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split

# firsr lets initialize our data
df = pd.read_csv('cars_cleaned.csv')
X = df.drop(columns=['price'])
y = df['price']

#show which columns are categorical
categorical_features = ['brand', 'model', 'body_type', 'transmission', 'fuel']

#divide dataset to 80/20 % for testing and learning
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Learning
model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    verbose=100,  # show result every 100 iterations
)

print('LEarning  CatBoost...')

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_test, y_test),
    early_stopping_rounds=50, #safe way to avoid ovefitting
)


train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print('Train score:', train_score)
print('Test score:', test_score)

#Lets save model
model.save_model('alishka.ai_model.cbm')
print('Saved successfully')
