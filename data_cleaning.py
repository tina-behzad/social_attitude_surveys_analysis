import pandas as pd
import numpy as np
from constants.likert_mappings import CLIMATE_GPT_LIKERT_MAPS, CLIMATE_LIT_LIKERT_MAPS, IMMIGRATION_LIT_LIKERT_MAPS, \
    IMMIGRATION_GPT_LIKERT_MAPS, DEI_GPT_LIKERT_MAPS, DEI_LIT_LIKERT_MAPS
from constants.survey_constants import QUESTION_COLS


class cleaning_pipeline:
    @staticmethod
    def clean_data(df, topic):
        total_rows = df.shape[0]
        data = df[df["Consent"] == "I agree"]
        total_consented = data.shape[0]
        #choose one question column and drop nan values to remove screened out rows
        if topic == "climate_change":
            data = data.dropna(subset=['Q10'])
        elif topic == "immigration":
            data = data.dropna(subset=['Q8_1'])
        elif topic == "DEI":
            data = data.dropna(subset=['Q43_1'])
        total_after_screening = data.shape[0]
        # treat empty strings as missing too (common in Qualtrics exports)
        if topic == "climate_change":
            # 1. Create the 'userID' column by filling missing ProlificId with participantId
            data['userID'] = data['ProlificId'].fillna(data['participantId'])
            # 2. Create the 'source' column based on which column was not empty
            # If ProlificId is not null, source is 'Prolific', else it's 'connect'
            data['source'] = np.where(data['ProlificId'].notna(), 'Prolific', 'connect')
            # 3. Drop the original columns
            data.drop(columns=['ProlificId', 'participantId'], inplace=True)
            lit_cols = list(CLIMATE_LIT_LIKERT_MAPS.keys())
            gpt_cols = list(CLIMATE_GPT_LIKERT_MAPS.keys())
            all_answer_cols = lit_cols + gpt_cols
            data[all_answer_cols] = data[all_answer_cols].replace(r"^\s*$", np.nan, regex=True)

            # partial_mask = data[all_answer_cols].isna().any(axis=1)
            #
            # if partial_mask.any():
            #     partial_user_ids = data.loc[partial_mask, "userID"]
            #
            #     print("\n=== PARTIALLY COMPLETED RESPONSES ===")
            #     print(f"Number of partial rows: {partial_user_ids.shape[0]}")
            #     print("userIDs (first 20):")
            #     print(partial_user_ids.head(20).tolist())

            before_drop_partial = data.shape[0]
            data = data.dropna(subset=all_answer_cols)
            after_drop_partial = data.shape[0]
            # 3) Apply per-column Likert mappings
            for c, mp in {**CLIMATE_LIT_LIKERT_MAPS, **CLIMATE_GPT_LIKERT_MAPS}.items():
                if c in data.columns:
                    data[c] = data[c].map(mp)

            # 4) Safety check: mapping shouldn’t introduce NaNs
            # (If you intentionally mapped "Don't know" -> np.nan, those rows were already dropped above.)
            unmapped = data[all_answer_cols].isna().any(axis=1)
            _ = data.shape, unmapped.shape
            if unmapped.any():
                #uncomment if logging is needed
                # bad_rows = data.loc[unmapped, ["userID"]+all_answer_cols]
                # print("\n=== UNMAPPED ROWS DETECTED ===")
                # print(f"Number of bad rows: {bad_rows.shape[0]}")
                # print("First 10 problematic rows:")
                # print(bad_rows.head(10))
                bad_rows = int(unmapped.sum())
                raise ValueError(
                    f"Likert mapping produced NaNs in {bad_rows} rows. "
                    "Check for unexpected string values or update your mappings."
                )
        else:
            lit_cols = QUESTION_COLS[f"{topic}_lit_question_column_names"]
            gpt_cols = QUESTION_COLS[f"{topic}_gpt_question_column_names"]
            all_answer_cols = lit_cols + gpt_cols
            data[all_answer_cols] = data[all_answer_cols].replace(r"^\s*$", np.nan, regex=True)

            before_drop_partial = data.shape[0]
            data = data.dropna(subset=all_answer_cols+["Label"])
            after_drop_partial = data.shape[0]
            # 3) Apply per-column Likert mappings
            for c, mp in {**DEI_LIT_LIKERT_MAPS, **DEI_GPT_LIKERT_MAPS}.items():
                if c in data.columns:
                    data[c] = data[c].map(mp)

            # 4) Safety check: mapping shouldn’t introduce NaNs
            # (If you intentionally mapped "Don't know" -> np.nan, those rows were already dropped above.)
            unmapped = data[all_answer_cols].isna().any(axis=1)
            _ = data.shape, unmapped.shape
            if unmapped.any():
                # uncomment if logging is needed
                # bad_rows = data.loc[unmapped, ["userID"]+all_answer_cols]
                # print("\n=== UNMAPPED ROWS DETECTED ===")
                # print(f"Number of bad rows: {bad_rows.shape[0]}")
                # print("First 10 problematic rows:")
                # print(bad_rows.head(10))
                bad_rows = int(unmapped.sum())
                raise ValueError(
                    f"Likert mapping produced NaNs in {bad_rows} rows. "
                    "Check for unexpected string values or update your mappings."
                )

        print(
            f"Initial rows: {total_rows}\n"
            f"Rows after consent: {total_consented}\n"
            f"Rows after screening: {total_after_screening}\n"
            f"Rows before dropping partial answers: {before_drop_partial}\n"
            f"Rows after dropping partial answers: {after_drop_partial}\n"
        )
        # print("\n=== ROW COUNTS BY LABEL ===")
        # label_counts = data.groupby("Label").size().sort_values(ascending=False)
        # print(label_counts)
        data.to_csv(f"./data/{topic}_cleaned.csv", index = False)

    @staticmethod
    def add_secondary_labels(df1,df2):
        df2 = df2.apply(
            lambda col: col.str.strip('"') if col.dtype == "object" else col
        )
        df2_subset = df2[["userID", "SASSY_Label"]]

        final_df = df1.merge(
            df2_subset,
            on="userID",
            how="left"
        )

        final_df.to_csv("./data/climate_cleaned_with_Sassy_labels.csv", index=False)


if __name__ == "__main__":
    #climate
    # df = pd.read_csv("data/climate_cleaned.csv")
    # df2= pd.read_csv("./data/6flags_labels.csv")
    # cleaning_pipeline.clean_data(df,"climate_change")
    # cleaning_pipeline.add_secondary_labels(df,df2)
    #immigration
    df = pd.read_csv("./data/DEI_raw.csv")
    cleaning_pipeline.clean_data(df,"DEI")
