import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report


if __name__ == '__main__':
    # Завантаження вхідних даних (той самий набір, що й у завданні 2.1)
    input_file = 'data_random_forests.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]

    # Розбиття даних на навчальний та тестовий набори
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5)

    # Визначення сітки значень параметрів. Перший словник варіює max_depth
    # при фіксованому n_estimators=100, другий — навпаки. Усього 9 комбінацій.
    parameter_grid = [
        {'n_estimators': [100], 'max_depth': [2, 4, 7, 12, 16]},
        {'max_depth': [4], 'n_estimators': [25, 50, 100, 250]}
    ]

    # Дві метрики оптимізації: precision і recall (зважені)
    metrics = ['precision_weighted', 'recall_weighted']

    for metric in metrics:
        print("\n##### Searching optimal parameters for", metric)

        # Сітковий пошук із 5-кратною перехресною перевіркою
        classifier = GridSearchCV(
            ExtraTreesClassifier(random_state=0),
            parameter_grid, cv=5, scoring=metric
        )
        classifier.fit(X_train, y_train)

        # Виведення оцінок для кожної комбінації параметрів
        print("\nGrid scores for the parameter grid:")
        results = classifier.cv_results_
        for i in range(len(results['params'])):
            print(results['params'][i], '-->',
                  round(results['mean_test_score'][i], 3))

        print("\nBest parameters:", classifier.best_params_)

        # Звіт із результатами на тестовому наборі
        y_pred = classifier.predict(X_test)
        print("\nPerformance report:\n")
        print(classification_report(y_test, y_pred))
