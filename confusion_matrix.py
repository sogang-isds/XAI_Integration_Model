import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score
import copy
import os
from argparse import ArgumentParser
import pandas as pd

def get_new_fig(fn, figsize=[9, 9]):
    """Init graphics"""
    fig1 = plt.figure(fn, figsize)
    ax1 = fig1.gca()  # Get Current Axis
    ax1.cla()  # clear existing plot
    return fig1, ax1

def make_confusion_matrix(test_y, y_pred, results_path, result_title):
    
    cm = confusion_matrix(test_y.astype(int), y_pred.astype(int))
    conf_mat = confusion_matrix(test_y.astype(int),  y_pred.astype(int), normalize="true")
    annot_label = copy.deepcopy(cm).astype(str)
    macro_acc = 0
    for i in range(cm.shape[0]):
        macro_acc += conf_mat[i][i]
        for j in range(cm.shape[1]):
            annot_label[i][j] = f"{conf_mat[i][j]:.2%}\n[{cm[i][j]}/{np.sum(cm[i])}]"
    macro_acc /= cm.shape[0]
    acc = accuracy_score(test_y.astype(int),  y_pred.astype(int))
    fig, ax1 = get_new_fig("Conf matrix default", figsize=[5,5])
    x_axis_labels=["Healthy", "Mild to Moderate", "Severe"]
    y_axis_labels=["Healthy", "Mild to Moderate", "Severe"]
    sns.heatmap(conf_mat, cmap='Oranges', ax=ax1, annot = annot_label, annot_kws={"size": 12}, fmt='',
                xticklabels=x_axis_labels, yticklabels=y_axis_labels)
    plt.xlabel("Predicted",fontsize=15)
    plt.ylabel("True Label",fontsize=15)
    ax1.yaxis.set_label_coords(-0.2,0.5)
    ax1.xaxis.set_label_coords(0.5,-0.15)

    plt.title(f"{str(result_title)}")
    plt.tight_layout()
    # plt.show()
    plt.savefig(f"{results_path}/data_{len(y_pred)}_{str(result_title)}_macro{round(macro_acc,3)}_micro{round(acc,3)}.png")
    plt.close()
    
def main() :
    parser = ArgumentParser()
    parser.add_argument("--results_path", type=str, default="/path/to/home/jhjang/whisper_ddk_v2/epoch2_logs", help="path to save results")
    parser.add_argument("--pred_csv", type=str, required=True, help="path to the predicted labels csv file")
    parser.add_argument("--gt_csv", type=str, default = "/path/to/home/jhjang/xai_ddk_multi/interspeech_logs/test_logs/test_severities.csv", help="path to the ground truth labels csv file")
    args = parser.parse_args()
    
    pred_df = pd.read_csv(args.pred_csv, dtype= str)
    pred_df = pred_df.sort_values(by="id", ascending=True)
    pred_df = pred_df[pred_df["id"] != "EUMCS40"]
    pred_df = pred_df[pred_df["id"] != "EUMCS33"]
    pred_df = pred_df[(pred_df["id"] != "EUMCS11") & (pred_df["id"] != "EUMCS18") & (pred_df["id"] != "EUMCS80")]
    task_id = os.path.basename(args.pred_csv).split("_")[1]

    label_df = pd.read_csv(args.gt_csv, dtype= str)
    label_df = label_df.sort_values(by="id", ascending=True)
    label_df = label_df[label_df["id"] != "EUMCS40"]
    label_df = label_df[label_df["id"] != "EUMCS33"]
    label_df = label_df[(label_df["id"] != "EUMCS11") & (label_df["id"] != "EUMCS18") & (label_df["id"] != "EUMCS80")]
    
    pred_y = pred_df['severity'].values
    test_y = label_df['severity'].values
    
    print(f"\n**{task_id} 모델 성능 평가**")
    print(f"{task_id} test accuracy: {accuracy_score(test_y, pred_y)}")
    print(f"{task_id} balanced accuracy: {balanced_accuracy_score(test_y, pred_y)}")
    print(f"{task_id} macro f1 score: {f1_score(test_y, pred_y, average='macro')}")
    print(f"{task_id} 맞은 개수: [ {np.sum(np.array(pred_y) == test_y)} / {len(pred_y)} ]")
    
    results_title = f"task_{task_id}"
    make_confusion_matrix(test_y, pred_y, args.results_path, results_title)
    
if __name__ == "__main__":
    main()