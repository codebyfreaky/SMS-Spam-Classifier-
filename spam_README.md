### 2) SMS Spam Classifier — `README.md`

```markdown
# SMS Spam Classifier

Classic NLP baseline: classify SMS messages as spam or ham using TF-IDF features and scikit-learn classifiers.

## Dataset

- File: `spam.csv`
- Columns: `label`, `message`
- Split: 80/20 train/test, `random_state=42`

## Pipeline

1. Encode labels (`LabelEncoder`)
2. Vectorize text with `TfidfVectorizer(stop_words="english")`
3. Train `MultinomialNB` and `LogisticRegression`
4. Report train/test accuracy

## Stack

- pandas, scikit-learn

## Setup & run

```bash
pip install pandas scikit-learn
python spam_classifier.py
Keep spam.csv next to the script.

Example extension (predict one message)
Python

msg = ["Congratulations! You won a free prize. Call now."]
print(model.predict(ve.transform(msg)))
