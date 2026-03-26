import numpy as np

####CLIMATE

Q10_MAP = {
    "Extremely important": 5,
    "Very important": 4,
    "Somewhat important": 3,
    "Not too important": 2,
    "Not at all important": 1
}
Q41_MAP = {
    "Very worried": 4,
    "Somewhat worried": 3,
    "Not very worried": 2,
    "Not at all worried": 1
}
Q13_MAP = {
    "A great deal": 4,
    "A moderate amount": 3,
    "Only a little": 2,
    "Not at all": 1,
    "Don't know": np.nan
}

Q43_MAP = {
    "A great deal": 4,
    "A moderate amount": 3,
    "Only a little": 2,
    "Not at all": 1,
    "Don't know": np.nan
}

Q12_MAP = {
    "Extremely bad": -2,
    "Bad": -1,
    "Neither good nor bad": 0,
    "Good": 1,
    "Extremely good": 2
}

Q11_MAP = {
    "Favor": 1,
    "Neither favor or oppose": 0,
    "Oppose": -1
}

Q14_MAP = {
    "Strongly Agree": 2,
    "Somewhat Agree": 1,
    "Neutral": 0,
    "Somewhat Disagree": -1,
    "Strongly Disagree": -2
}

Q7_MAP = {
    "A great deal": 5,
    "A lot": 4,
    "A moderate amount": 3,
    "A little": 2,
    "None at all": 1
}

Q44_MAP = {
    "Alwyas": 5,
    "Often": 4,
    "Sometimes": 3,
    "Rarely": 2,
    "Never": 1
}

Q45_MAP = {
    "Extremely likely": 5,
    "Very likely": 4,
    "Moderately likely": 3,
    "Slightly likely": 2,
    "Not at all likely": 1
}

Q16_MAP = {
    "Make all unauthorized immigrants felons and send them back to their home country.": 1,
    "Have a guest worker program that allows unauthorized immigrants to remain in the United States in order to work, but only for a limited amount of time.": 2,
    "Allow unauthorized immigrants to remain in the United States and eventually qualify for U.S. citizenship, but only if they meet certain  requirements like paying back taxes and fines, learning English, and passing background checks.":3,
    "Allow unauthorized immigrants to remain in the United States and eventually qualify for U.S. citizenship, without penalties.":4
}
Q17_MAP = {
    "Should be sent back where they came from.": 1,
    "Should be allowed to live and work in the U.S.":2
}

CLIMATE_LIT_LIKERT_MAPS = {
    "Q10": Q10_MAP,
    "Q41": Q41_MAP,
    "Q13": Q13_MAP,
    "Q43": Q43_MAP,
    "Q12": Q12_MAP,
    "Q11": Q11_MAP,
    "Q14_1": Q14_MAP,
    "Q14_2": Q14_MAP,
}

CLIMATE_GPT_LIKERT_MAPS = {
    "Q7_1": Q7_MAP,
    "Q7_2": Q7_MAP,
    "Q7_3": Q7_MAP,
    "Q7_4": Q7_MAP,
    "Q7_5": Q7_MAP,
    "Q7_6": Q7_MAP,
    "Q44": Q44_MAP,
    "Q45": Q45_MAP,
    "Q46": Q45_MAP,
}

SURVEY_LIKERT_MAP = {
        "Not at all": 1,
        "Slightly": 2,
        "Moderately": 3,
        "Considerably": 4,
        "Extremely": 5,
    }

IMMIGRATION_GPT_LIKERT_MAPS = {
    "Q8_1": Q14_MAP,
    "Q8_2": Q14_MAP,
    "Q8_3": Q14_MAP,
    "Q8_4": Q14_MAP,
    "Q8_5": Q14_MAP,
    "Q8_6": Q14_MAP,
    "Q8_7": Q14_MAP,
    "Q8_8": Q14_MAP,
    "Q8_9": Q14_MAP,
}

IMMIGRATION_LIT_LIKERT_MAPS = {
    "Q20_1": Q14_MAP,
    "Q20_2": Q14_MAP,
    "Q20_3": Q14_MAP,
    "Q20_4": Q14_MAP,
    "Q20_5": Q14_MAP,
    "Q20_6": Q14_MAP,
    "Q20_7": Q14_MAP,
    "Q14_2": Q14_MAP,
    "Q16": Q16_MAP,
    "Q17": Q17_MAP
}

DEI_GPT_LIKERT_MAPS = {
    "Q43_1": Q14_MAP,
    "Q43_2": Q14_MAP,
    "Q43_3": Q14_MAP,
    "Q43_4": Q14_MAP,
    "Q43_5": Q14_MAP,
    "Q43_6": Q14_MAP,
    "Q43_7": Q14_MAP,
    "Q43_8": Q14_MAP,
    "Q43_9": Q14_MAP,
}

DEI_LIT_LIKERT_MAPS = {
    "Q21_1": Q14_MAP,
    "Q21_2": Q14_MAP,
    "Q21_3": Q14_MAP,
    "Q21_4": Q14_MAP,
    "Q21_5": Q14_MAP,
    "Q21_6": Q14_MAP,
    "Q21_7": Q14_MAP,
    "Q21_8": Q14_MAP,
    "Q21_9": Q14_MAP,
}