# Create a new Python file called 'create_features.py' and run this:
import pickle

# The feature names from your model
final_features = [
    'Customer Age',
    'Customer Gender_encoded', 
    'Ticket Type_encoded',
    'Ticket Priority_encoded',
    'Ticket Channel_encoded',
    'purchase_to_ticket_days',
    'resolution_hours',
    'description_length',
    'subject_length',
    'is_expensive_product',
    'priority_numeric',
    'is_phone_chat',
    'has_problem_words',
    'has_urgent_words'
]

# Save the feature names
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(final_features, f)

print("feature_names.pkl created successfully!")