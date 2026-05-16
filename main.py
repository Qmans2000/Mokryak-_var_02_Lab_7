import pandas as pd
import numpy as np
from sklearn import linear_model
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

df = pd.read_csv('data.csv')


#3. Проаналізуйте структуру даних.

print(df.head(150))
X = np.array(df[["id","radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst","compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"]])
Y = np.array(df["diagnosis"])


#4. Адаптуйте дані, щоб було можливим створити найбільш
#ефективну модель класифікації.

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

#5. Розділіть дані на тестову та навчальну вибірки.Побудуйте модель
#машинного навчання, яка дозволяє прогнозувати придатність до
#споживання води.

model = linear_model.LogisticRegression()
model.fit(X_train_scaled, Y_train)

Y_pred = model.predict(X_test_scaled)

#6. Виведіть на екран характеристики ефективності моделі: матрицю
#помилок, загальну точність, повноту.

print(f"Матриця помилок:\n{confusion_matrix(Y_test, Y_pred)}")
print(f"Звіт класифікації:\n{classification_report(Y_test, Y_pred)}")
print(f"Точність: {accuracy_score(Y_test, Y_pred)}")
#7. Зробіть висновки про ефективність створеної моделі.

print("Модель показала хорошу точність, але для більш детального аналізу слід розглянути інші метрики, такі як повнота та F1-міра, щоб оцінити баланс між помилками першого та другого роду.")