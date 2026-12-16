
import json
import pandas as pd
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from preprocess_text import preprocess_text


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "preprocessed_emails.csv"
)

LEGITIMATE_DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "legitimate_emails.csv"
)

MODEL_DIR = PROJECT_ROOT / "src" / "models"

# Expanded threshold range
THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]

# Minimum spam recall required for threshold selection
MIN_SPAM_RECALL = 0.90


# ==========================================
# 1. LOAD DATASETS
# ==========================================

def load_dataset():

    print("\nLoading original email dataset...")

    original_df = pd.read_csv(DATASET_PATH)

    print("Original emails:", len(original_df))

    print("\nLoading additional legitimate emails...")

    additional_df = pd.read_csv(LEGITIMATE_DATASET_PATH)

    additional_df["text"] = (
        additional_df["text"]
        .fillna("")
        .apply(preprocess_text)
    )

    additional_df = additional_df[["text", "label"]]

    print("\n========== DATASET SUMMARY ==========")

    print("Original emails:", len(original_df))
    print("Additional legitimate emails:", len(additional_df))

    print("\nOriginal label distribution:")
    print(original_df["label"].value_counts())

    print("\nAdditional label distribution:")
    print(additional_df["label"].value_counts())

    return original_df, additional_df


# ==========================================
# 2. PREPARE DATA
# ==========================================

def prepare_data(df):

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str)

    df = df[df["text"].str.strip() != ""].copy()

    X = df["text"].reset_index(drop=True)
    y = df["label"].reset_index(drop=True)

    return X, y


# ==========================================
# 3. THREE-WAY DATA SPLIT
# ==========================================

def split_data(X, y, additional_X, additional_y):

    print("\nCreating training, validation and testing datasets...")

    # 60% training, 40% remaining
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    # 20% validation, 20% testing
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # Add additional legitimate emails ONLY to training
    X_train = pd.concat(
        [X_train, additional_X],
        ignore_index=True
    )

    y_train = pd.concat(
        [y_train, additional_y],
        ignore_index=True
    )

    print("\n========== DATA SPLIT SUMMARY ==========")

    print("Original training emails:", len(X_train) - len(additional_X))
    print("Additional training emails:", len(additional_X))
    print("Final training emails:", len(X_train))
    print("Validation emails:", len(X_validation))
    print("Testing emails:", len(X_test))

    print("\nTraining label distribution:")
    print(y_train.value_counts())

    print("\nValidation label distribution:")
    print(y_validation.value_counts())

    print("\nTesting label distribution:")
    print(y_test.value_counts())

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )


# ==========================================
# 4. TF-IDF FEATURE EXTRACTION
# ==========================================

def apply_tfidf(X_train, X_validation, X_test):

    print("\nConverting emails into numerical features...")

    vectorizer = TfidfVectorizer(
        max_features=5000
    )

    # Fit ONLY on training data
    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_validation_tfidf = vectorizer.transform(X_validation)

    X_test_tfidf = vectorizer.transform(X_test)

    print("\n========== TF-IDF SUMMARY ==========")

    print("Training shape:", X_train_tfidf.shape)
    print("Validation shape:", X_validation_tfidf.shape)
    print("Testing shape:", X_test_tfidf.shape)

    print(
        "Vocabulary size:",
        len(vectorizer.get_feature_names_out())
    )

    return (
        X_train_tfidf,
        X_validation_tfidf,
        X_test_tfidf,
        vectorizer
    )


# ==========================================
# 5. TRAIN NAIVE BAYES
# ==========================================

def train_naive_bayes(X_train_tfidf, y_train):

    print("\nTraining Multinomial Naive Bayes...")

    model = MultinomialNB()

    model.fit(X_train_tfidf, y_train)

    print("Naive Bayes training completed!")

    return model


# ==========================================
# 6. TRAIN LOGISTIC REGRESSION
# ==========================================

def train_logistic_regression(X_train_tfidf, y_train):

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(X_train_tfidf, y_train)

    print("Logistic Regression training completed!")

    return model


# ==========================================
# 7. GET SPAM PROBABILITIES
# ==========================================

def get_spam_probabilities(model, X_data):

    spam_class_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        X_data
    )[:, spam_class_index]

    return probabilities


# ==========================================
# 8. EVALUATE MODEL AT A THRESHOLD
# ==========================================

def evaluate_at_threshold(
    y_true,
    spam_probabilities,
    threshold,
    model_name
):

    predictions = (
        spam_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    false_positives = matrix[0, 1]
    false_negatives = matrix[1, 0]

    return {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "confusion_matrix": matrix,
        "predictions": predictions
    }


# ==========================================
# 9. VALIDATION THRESHOLD EVALUATION
# ==========================================

def select_best_threshold(
    model,
    X_validation_tfidf,
    y_validation,
    model_name
):

    print(
        f"\n========== VALIDATION: {model_name} =========="
    )

    probabilities = get_spam_probabilities(
        model,
        X_validation_tfidf
    )

    results = []

    print(
        f"\n{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'FP':<8}"
        f"{'FN':<8}"
    )

    print("-" * 76)

    for threshold in THRESHOLDS:

        result = evaluate_at_threshold(
            y_validation,
            probabilities,
            threshold,
            model_name
        )

        results.append(result)

        print(
            f"{threshold:<12.2f}"
            f"{result['accuracy'] * 100:<12.2f}"
            f"{result['precision'] * 100:<12.2f}"
            f"{result['recall'] * 100:<12.2f}"
            f"{result['f1_score'] * 100:<12.2f}"
            f"{result['false_positives']:<8}"
            f"{result['false_negatives']:<8}"
        )

    # Require at least 90% spam recall
    eligible_results = [
        result for result in results
        if result["recall"] >= MIN_SPAM_RECALL
    ]

    if eligible_results:

        # Prefer fewer false positives.
        # Tie-break using fewer false negatives,
        # then higher F1, then higher accuracy.
        best_result = min(
            eligible_results,
            key=lambda result: (
                result["false_positives"],
                result["false_negatives"],
                -result["f1_score"],
                -result["accuracy"]
            )
        )

    else:

        # Fallback: maximize recall
        best_result = max(
            results,
            key=lambda result: (
                result["recall"],
                -result["false_positives"],
                result["f1_score"]
            )
        )

    best_threshold = best_result["threshold"]

    print("\nSelected validation threshold:", best_threshold)

    print(
        "Validation spam recall:",
        f"{best_result['recall'] * 100:.2f}%"
    )

    print(
        "Validation false positives:",
        best_result["false_positives"]
    )

    print(
        "Validation false negatives:",
        best_result["false_negatives"]
    )

    return best_threshold, results


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

def final_test_evaluation(
    model,
    X_test_tfidf,
    y_test,
    threshold,
    model_name
):

    print(
        f"\n========== FINAL TEST: {model_name} =========="
    )

    probabilities = get_spam_probabilities(
        model,
        X_test_tfidf
    )

    result = evaluate_at_threshold(
        y_test,
        probabilities,
        threshold,
        model_name
    )

    print(f"\nSelected threshold: {threshold:.2f}")

    print(f"Accuracy: {result['accuracy'] * 100:.2f}%")

    print(f"Spam precision: {result['precision'] * 100:.2f}%")

    print(f"Spam recall: {result['recall'] * 100:.2f}%")

    print(f"Spam F1-score: {result['f1_score'] * 100:.2f}%")

    print("False positives:", result["false_positives"])

    print("False negatives:", result["false_negatives"])

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            result["predictions"],
            labels=[0, 1],
            target_names=["Ham (Legitimate)", "Spam"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(result["confusion_matrix"])

    return result


# ==========================================
# 11. SAVE TRAINED MODELS
# ==========================================

def save_models(nb_model, lr_model, vectorizer):

    print("\nSaving trained models...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        nb_model,
        MODEL_DIR / "naive_bayes_model.pkl"
    )

    joblib.dump(
        lr_model,
        MODEL_DIR / "logistic_regression_model.pkl"
    )

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    print("All models saved successfully!")

    print("Model directory:", MODEL_DIR)


# ==========================================
# 12. SAVE SELECTED THRESHOLDS
# ==========================================

def save_thresholds(nb_threshold, lr_threshold):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "naive_bayes": nb_threshold,
        "logistic_regression": lr_threshold
    }

    threshold_path = MODEL_DIR / "thresholds.json"

    with open(threshold_path, "w", encoding="utf-8") as file:

        json.dump(
            thresholds,
            file,
            indent=4
        )

    print("\nSelected thresholds saved successfully!")

    print("Threshold file:", threshold_path)


# ==========================================
# 13. SAVE VALIDATION REPORT
# ==========================================

def save_validation_report(nb_results, lr_results):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    all_results = nb_results + lr_results

    report_rows = []

    for result in all_results:

        report_rows.append({
            "model": result["model"],
            "threshold": result["threshold"],
            "accuracy": round(result["accuracy"] * 100, 2),
            "spam_precision": round(result["precision"] * 100, 2),
            "spam_recall": round(result["recall"] * 100, 2),
            "spam_f1_score": round(result["f1_score"] * 100, 2),
            "false_positives": result["false_positives"],
            "false_negatives": result["false_negatives"]
        })

    report_df = pd.DataFrame(report_rows)

    report_path = MODEL_DIR / "threshold_evaluation.csv"

    report_df.to_csv(
        report_path,
        index=False
    )

    print("\nValidation report saved successfully!")

    print("Report file:", report_path)


# ==========================================
# 14. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    # Load datasets
    original_df, additional_df = load_dataset()

    # Prepare original dataset
    X_original, y_original = prepare_data(original_df)

    # Prepare additional legitimate dataset
    X_additional, y_additional = prepare_data(additional_df)

    # Three-way split
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = split_data(
        X_original,
        y_original,
        X_additional,
        y_additional
    )

    # TF-IDF
    (
        X_train_tfidf,
        X_validation_tfidf,
        X_test_tfidf,
        vectorizer
    ) = apply_tfidf(
        X_train,
        X_validation,
        X_test
    )

    # ======================================
    # NAIVE BAYES
    # ======================================

    nb_model = train_naive_bayes(
        X_train_tfidf,
        y_train
    )

    nb_threshold, nb_validation_results = select_best_threshold(
        nb_model,
        X_validation_tfidf,
        y_validation,
        "Naive Bayes"
    )

    nb_result = final_test_evaluation(
        nb_model,
        X_test_tfidf,
        y_test,
        nb_threshold,
        "Naive Bayes"
    )

    # ======================================
    # LOGISTIC REGRESSION
    # ======================================

    lr_model = train_logistic_regression(
        X_train_tfidf,
        y_train
    )

    lr_threshold, lr_validation_results = select_best_threshold(
        lr_model,
        X_validation_tfidf,
        y_validation,
        "Logistic Regression"
    )

    lr_result = final_test_evaluation(
        lr_model,
        X_test_tfidf,
        y_test,
        lr_threshold,
        "Logistic Regression"
    )

    # ======================================
    # SAVE MODELS AND EVALUATION RESULTS
    # ======================================

    save_models(
        nb_model,
        lr_model,
        vectorizer
    )

    save_thresholds(
        nb_threshold,
        lr_threshold
    )

    save_validation_report(
        nb_validation_results,
        lr_validation_results
    )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n========== FINAL THRESHOLD SUMMARY ==========")

    print("Naive Bayes threshold:", nb_threshold)

    print("Logistic Regression threshold:", lr_threshold)

    print("\n========== TRAINING COMPLETED ==========")
