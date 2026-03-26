###GENERAL
QUESTION_COLS = {
    "climate_change_lit_question_column_names": ["Q10", "Q41", "Q13", "Q43", "Q12", "Q11", "Q14_1", "Q14_2"],
    "climate_change_lit_survey_column_names": ["Q47_1","Q47_2", "Q47_3", "Q47_4"],
    "climate_change_gpt_question_column_names": ["Q7_1", "Q7_2", "Q7_3", "Q7_4", "Q7_5", "Q7_6", "Q44", "Q45", "Q46"],
    "climate_change_gpt_survey_column_names": ["Q48_1","Q48_2", "Q48_3", "Q48_4"],
    "immigration_lit_question_column_names": ["Q20_1", "Q20_2", "Q20_3", "Q20_4", "Q20_5", "Q20_6", "Q20_7", "Q16",
                                              "Q17"],
    "immigration_lit_survey_column_names": ["Q44_1","Q44_2", "Q44_3", "Q44_4"],
    "immigration_gpt_question_column_names": ["Q8_1", "Q8_2", "Q8_3", "Q8_4", "Q8_5", "Q8_6", "Q8_7", "Q8_8", "Q8_9"],
    "immigration_gpt_survey_column_names": ["Q43_1","Q43_2", "Q43_3", "Q43_4"],
    "DEI_lit_question_column_names": ["Q21_1", "Q21_2", "Q21_3", "Q21_4", "Q21_5", "Q21_6", "Q21_7", "Q21_8",
                                      "Q21_9"],
    "DEI_lit_survey_column_names": ["Q45_1","Q45_2", "Q45_3", "Q45_4"],
    "DEI_gpt_question_column_names": ["Q43_1", "Q43_2", "Q43_3", "Q43_4", "Q43_5", "Q43_6", "Q43_7", "Q43_8", "Q43_9"],
    "DEI_gpt_survey_column_names": ["Q44_1","Q44_2", "Q44_3", "Q44_4"]
}

OUTCOME_PREDICTORS = {
    "climate_change" :{
        "action": ["Q44"],
        "policy": ["Q45", "Q11"],
        "discussion": ["Q46"],
    },
    "immigration" :
        {
            "action": ["Q8_8"],
            "policy":["Q8_7","Q8_9","Q16","Q17"]
        },
    "DEI":
        {
            "action": ["Q43_8","Q43_9"],
            "policy":["Q43_7","Q21_1","Q21_2","Q21_3"]
        }
}

PERSONAS = {
    "climate_change": [
        "Advocate for Avoiding Climate Alarmism",
        "Climate Policy Skeptic",
        "Neutral observer of Climate Change",
        "Advocate for Balanced Climate Action",
        "Advocate for Proactive Climate Policy",
        "Climate Action Advocate"
    ],
    "immigration": [
        "Advocate for Border Integrity",
        "Advocate for Selective Immigration",
        "Neutral Observer",
        "Advocate for Balanced Immigration",
        "Pragmatic Immigration Supporter",
        "Advocate for Global Mobility"
    ],
    "DEI": [
        "Advocate for Meritocracy",
        "Advocate for Individual-Centered Fairness",
        "Neutral Observer",
        "Advocate for Balanced Opportunity",
        "Advocate for Inclusive Culture",
        "Advocate for Structural Equity"
    ]
}

DEMOGRAPHIC_INFO_COLS = {
        "race": "Q34",
        "age": "Q35",
        "gender": "Q36",
        "education": "Q37"
}