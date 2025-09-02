import streamlit as st
import pandas as pd
import pickle

# Declare the teams and venues
teams = ['Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
         'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
         'Rajasthan Royals', 'Delhi Capitals']

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
          'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
          'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
          'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
          'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
          'Sharjah', 'Mohali', 'Bengaluru']

# Load the trained pipeline
pipe = pickle.load(open('pipe.pkl', 'rb'))

# Streamlit app setup
st.title('IPL Winning Team Predictor')

# Create columns for user input
col1, col2 = st.columns(2)

with col1:
    battingteam = st.selectbox('Select the batting team', sorted(teams))

with col2:
    bowlingteam = st.selectbox('Select the bowling team', sorted(teams))

city = st.selectbox('Select the city where the match is being played', sorted(cities))

# Input for target, score, overs, and wickets
target = int(st.number_input('Target', step=1))

col3, col4, col5 = st.columns(3)

with col3:
    score = int(st.number_input('Score', step=1))

with col4:
    overs = int(st.number_input('Overs Completed', step=1))

with col5:
    wickets = int(st.number_input('Wickets Fallen', step=1))

# Handle specific cases
if score > target:
    st.write(f"{battingteam} won the match")
elif score == target - 1 and overs == 20:
    st.write("Match Drawn")
elif wickets == 10 and score < target - 1:
    st.write(f"{bowlingteam} may win the match")
elif battingteam == bowlingteam:
    st.write('Please select different teams.')

else:
    if 0 <= target <= 300 and 0 <= overs <= 20 and wickets <= 10 and score >= 0:
        try:
            if st.button('Predict Probability'):
                runs_left = target - score
                balls_left = 120 - (overs * 6)
                wickets_left = 10 - wickets
                current_run_rate = score / overs
                required_run_rate = (runs_left * 6) / balls_left

                # Create a DataFrame with input values
                input_df = pd.DataFrame({
                    'batting_team': [battingteam],
                    'bowling_team': [bowlingteam],
                    'city': [city],
                    'runs_left': [runs_left],
                    'balls_left': [balls_left],
                    'wickets_left': [wickets_left],  # Ensure this column exists
                    'total_runs_x': [target],
                    'cur_run_rate': [current_run_rate],
                    'req_run_rate': [required_run_rate]
                })

                # Display the input dataframe
                st.table(input_df)

                # Use the pipeline to transform and predict
                result = pipe.predict_proba(input_df)

                win_prob = result[0][1]
                loss_prob = result[0][0]

                st.header(f"{battingteam} - {round(win_prob * 100)}% chance to win")
                st.header(f"{bowlingteam} - {round(loss_prob * 100)}% chance to win")
        
        except ZeroDivisionError:
            st.error("Please fill all the required details")
    else:
        st.error('Invalid input, please check the format')
