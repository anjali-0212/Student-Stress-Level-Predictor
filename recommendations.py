def get_recommendations(stress_level):

    recommendations = {
        "Low": [
            "Maintain a balanced daily routine.",
            "Continue taking regular breaks during study.",
            "Maintain a consistent sleep schedule.",
            "Continue suitable physical activities.",
        ],

        "Moderate": [
            "Create a manageable study timetable.",
            "Break large assignments into smaller tasks.",
            "Take regular breaks between study sessions.",
            "Maintain a consistent sleep routine.",
            "Talk to a trusted person if you feel overwhelmed.",
        ],

        "High": [
            "Consider reducing avoidable academic overload.",
            "Make a realistic plan for pending assignments.",
            "Take breaks and maintain regular meals and sleep.",
            "Consider speaking with a trusted person.",
            "Seek qualified support if stress feels difficult to manage.",
        ],
    }

    return recommendations.get(
        stress_level,
        ["Consider discussing your concerns with a trusted person."]
    )