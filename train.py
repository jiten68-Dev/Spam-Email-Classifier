import pickle
from preprocess import load_data, clean_text
from model import TfidfNaiveBayes


def main():
    data = load_data("data/dataset.csv")
    data["message"] = data["message"].apply(clean_text)
    data = data[data["message"].str.len() >= 3].drop_duplicates(subset=["message"]).reset_index(drop=True)

    X = data["message"].values
    y = data["label"].values

    model = TfidfNaiveBayes(
        alpha=0.15,
        ngram_range=(1, 2),
        min_df=2,
        max_features=12000
    )
    model.fit(X, y)

    with open("model/trained_model.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Model trained successfully!")
    print(f"Algorithm     : TfidfNaiveBayes (unigrams + bigrams, alpha=0.15)")
    print(f"Training rows : {len(X)} (HAM={(y == 'ham').sum()}, SPAM={(y == 'spam').sum()})")
    print(f"Vocabulary    : {len(model.vectorizer.vocabulary_)} terms")
    print("Saved model   : model/trained_model.pkl")


if __name__ == "__main__":
    main()
