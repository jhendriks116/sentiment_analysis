from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def print_metrics(y_test, y_pred):
    #Prints classification report
    print(classification_report(y_test, y_pred))

def plot_confusion_matrix(y_test, y_pred, labels):
    #Generates confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot = True, fmt = 'd', cmap = 'Blues',
            xticklabels = labels,
            yticklabels = labels)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()