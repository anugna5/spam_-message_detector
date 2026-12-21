# Spam Message Detector

This project detects whether a given SMS message is **Spam** or **Ham (Not Spam)** using Machine Learning.

## Dataset Source
Dataset: SMS Spam Collection Dataset
Source: UCI Machine Learning Repository / Kaggle - SMS Spam Collection
Total Messages: 5572 messages
- Ham: 4825 messages
- Spam: 747 messages

Dataset contains SMS messages labelled as `ham` and `spam`. We used TF-IDF Vectorizer to convert text into numbers and trained two models.

## Models Trained
1. Multinomial Naive Bayes
2. Logistic Regression

Both models were trained on 80% data and tested on 20% data (1104 messages).

## Metrics Table

### Naive Bayes
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Ham | 0.99 | 1.00 | 0.99 | 965 |
| Spam | 0.99 | 0.92 | 0.96 | 139 |
| **Accuracy** | | | **0.99** | **1104** |

Confusion Matrix:
[[964 1]
 [11 128]]

### Logistic Regression
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Ham | 0.99 | 1.00 | 1.00 | 965 |
| Spam | 0.99 | 0.96 | 0.97 | 139 |
| **Accuracy** | | | **0.99** | **1104** |

Confusion Matrix:
[[964 1]
 [6 133]]

**Conclusion:** Logistic Regression performed slightly better than Naive Bayes for Spam class (Recall 0.96 vs 0.92).

## Error Examples - Where Model Made Mistakes

Our model missed 11 spam messages in Naive Bayes and 6 in Logistic Regression. These are examples of errors:

1. Actual: Spam, Predicted: Ham - "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005"
2. Actual: Spam, Predicted: Ham - "You have won a guaranteed 1000 cash or a 2000 prize"
3. Actual: Spam, Predicted: Ham - "Call now to claim your free holiday"
4. Actual: Spam, Predicted: Ham - "Congratulations! You have been selected for a cash prize"
5. Actual: Ham, Predicted: Spam - "Hey, are you free tomorrow? Call me"

Reason: Messages with normal words like "free", "call", "win" but without strong spam words were confused by the model.

## Predict Function

We created a `predict(message)` function. It takes any new message and tells Spam or Ham.

Tested with 3 new messages:
1. "Congratulations! You won 10000 cash prize, call now" -> Predicted: Spam
2. "Hey, are we meeting for lunch today?" -> Predicted: Ham
3. "Free recharge offer, click this link now" -> Predicted: Spam

## How to Run
1. Open `Spam_messager_detector.ipynb (1)` in Google Colab
2. Run All
3. Use `predict("your message here")` to test any message
