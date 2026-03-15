


import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request, session, redirect, url_for, send_from_directory
from mistralai.client import MistralClient
import json
from plotly.utils import PlotlyJSONEncoder
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__, template_folder="templates")
app.secret_key = 'YourAPIKEY(Via Mistral)'

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MISTRAL_API_KEY = "uCNyCL79rSlRcAZsDeULmQ4AziGYc6BE"
mistral = MistralClient(api_key=MISTRAL_API_KEY)

def preprocess_dataframe(df):
    # Remove all non-numeric columns for heatmap generation
    df = df.select_dtypes(include='number')
    
    if df.empty:
        raise ValueError("No numeric data available.")

    # Try converting columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop columns that do not have any numeric values
    df.dropna(axis=1, how='all', inplace=True)

    return df

def generate_conclusion(df, viz_type, final_summary=False):
    try:
        if final_summary:
            prompt = f"""
            You are analyzing a dataset. Please describe the dataset in a way that is easily understandable.
            - Explain what the dataset appears to be about.
            - Mention key trends, patterns, or insights without mathematical terms.
            - Describe what is happening overall in **5-10 lines** in a paragraph format.
            - Make it **human-friendly**, as if explaining to a non-technical person.
            Dataset Overview: {df.head(3).to_string()}
            Column Names: {list(df.columns)}
            """
        else:
            prompt = f"""
            Analyze this {viz_type} visualization and provide 6-7 key insights in bullet points.
            Dataset Summary: {df.describe()}
            """

        response = mistral.chat(
            model="mistral-small",
            messages=[
                {"role": "system", "content": "You are a data analysis expert."},
                {"role": "user", "content": prompt},
            ]
        )
        ai_output = response.choices[0].message.content
        return ai_output if final_summary else ai_output.split("\n")[:7]
    except Exception as e:
        return [f"❌ Error generating insights: {e}"]

def generate_heatmap(df, filename):
    numeric_df = df.select_dtypes(include='number')

    if numeric_df.shape[1] < 2:
        return None, ["❌ Not enough numeric columns to generate a heatmap. At least 2 required."]

    plt.figure(figsize=(6, 6), dpi=300)  # High-res
    sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm', square=True,
                cbar=True, linewidths=0.5, linecolor='white')

    plt.title("Correlation Heatmap", fontsize=16)
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close('all')

    return filename, generate_conclusion(df, "Heatmap")


@app.route('/')
def index():
    return render_template('index.html', datasets=os.listdir(UPLOAD_FOLDER))

@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/middle.html')
def middle():
    datasets = os.listdir(UPLOAD_FOLDER)
    return render_template('middle.html', datasets=datasets)

@app.route('/visualization')
def visualization():
    return render_template('visualization.html')

@app.route('/upload', methods=['POST'])
def upload():
    session["conclusions"] = {}
    file = request.files.get('file')
    if file and file.filename:
        filename = file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        session["selected_dataset"] = filename
        return redirect(url_for('middle'))
    return redirect(url_for('index'))


import plotly.express as px
import plotly.graph_objects as go

def fallback_chart(title, message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, showarrow=False, font=dict(size=20))
    fig.update_layout(title=title, template="plotly_white", width=900, height=600)
    return fig

def generate_bar_chart(df):
    if df.shape[1] >= 2:
        try:
            fig = px.bar(df, x=df.columns[0], y=df.columns[1], template="plotly_white", title="Bar Chart")
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Bar Chart")
        except:
            pass
    return fallback_chart("Bar Chart", "Not enough valid data"), ["❌ Bar chart could not be generated."]



def generate_pie_chart(df):
    if df.shape[1] >= 2:
        try:
            fig = px.pie(df, names=df.columns[0], values=df.columns[1], template="plotly_white", title="Pie Chart", hole=0.3)
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Pie Chart")
        except:
            pass
    return fallback_chart("Pie Chart", "Not enough valid data"), ["❌ Pie chart could not be generated."]

def generate_scatter_plot(df):
    if df.shape[1] >= 2:
        try:
            fig = px.scatter(df, x=df.columns[0], y=df.columns[1], template="plotly_white", title="Scatter Plot", opacity=0.8)
            fig.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Scatter Plot")
        except:
            pass
    return fallback_chart("Scatter Plot", "Not enough valid data"), ["❌ Scatter plot could not be generated."]

def generate_bubble_chart(df):
    if df.shape[1] >= 3:
        try:
            fig = px.scatter(df, x=df.columns[0], y=df.columns[1], size=df.columns[2], template="plotly_white", title="Bubble Chart", opacity=0.7)
            fig.update_traces(marker=dict(sizemode='area', line=dict(width=1, color='DarkSlateGrey')))
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Bubble Chart")
        except:
            pass
    return fallback_chart("Bubble Chart", "Not enough valid data"), ["❌ Bubble chart could not be generated."]

def generate_area_chart(df):
    if df.shape[1] >= 2:
        try:
            fig = px.area(df, x=df.columns[0], y=df.columns[1], template="plotly_white", title="Area Chart")
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Area Chart")
        except:
            pass
    return fallback_chart("Area Chart", "Not enough valid data"), ["❌ Area chart could not be generated."]

def generate_line_chart(df):
    if df.shape[1] >= 2:
        try:
            fig = px.line(df, x=df.columns[0], y=df.columns[1], template="plotly_white", title="Line Chart")
            fig.update_traces(line=dict(width=3))
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Line Chart")
        except:
            pass
    return fallback_chart("Line Chart", "Not enough valid data"), ["❌ Line chart could not be generated."]

def generate_box_plot(df):
    if df.shape[1] >= 2:
        try:
            fig = px.box(df, x=df.columns[0], y=df.columns[1], template="plotly_white", title="Box Plot")
            fig.update_layout(width=900, height=600, title_font_size=20, font=dict(size=14))
            return fig, generate_conclusion(df, "Box Plot")
        except:
            pass
    return fallback_chart("Box Plot", "Not enough valid data"), ["❌ Box plot could not be generated."]

def generate_radar_chart(df):
    if df.shape[1] >= 2:
        try:
            fig = go.Figure()
            for i in range(len(df)):
                fig.add_trace(go.Scatterpolar(
                    r=df.iloc[i, 1:].values,
                    theta=df.columns[1:],
                    fill='toself',
                    name=str(df.iloc[i, 0])
                ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True)),
                showlegend=True,
                template="plotly_white",
                title="Radar Chart",
                width=900,
                height=600,
                title_font_size=20,
                font=dict(size=14)
            )
            return fig, generate_conclusion(df, "Radar Chart")
        except:
            pass
    return fallback_chart("Radar Chart", "Not enough valid data"), ["❌ Radar chart could not be generated."]


@app.route('/analyze', methods=['POST'])
def analyze():
    selected_file = request.form.get('dataset')
    if not selected_file:
        return redirect(url_for('index'))

    df = pd.read_csv(os.path.join(UPLOAD_FOLDER, selected_file))
    numeric_df = preprocess_dataframe(df.copy())

    conclusions = {}
    image_dict = {}

     #Generate static heatmap
    heatmap_filename = os.path.join(UPLOAD_FOLDER, "heatmap.png")
    heatmap_path, conclusions["heatmap"] = generate_heatmap(numeric_df, heatmap_filename)
    image_dict["heatmap"] = heatmap_path  # Store the path to the static image

    # Generate other visualizations dynamically
    visualizations = [
        ("bar_chart", generate_bar_chart),
        ("pie_chart", generate_pie_chart),
        ("scatter_plot", generate_scatter_plot),
        ("bubble_chart", generate_bubble_chart),
        ("area_chart", generate_area_chart),
        ("line_chart", generate_line_chart),
        ("box_plot", generate_box_plot),
        ("radar_chart", generate_radar_chart)
    ]

    for chart_name, chart_func in visualizations:
        fig, conclusions[chart_name] = chart_func(numeric_df if 'scatter' in chart_name or 'bubble' in chart_name or 'area' in chart_name or 'line' in chart_name or 'box' in chart_name or 'radar' in chart_name else df)
        image_dict[chart_name] = json.loads(json.dumps(fig, cls=PlotlyJSONEncoder))

    final_conclusion = generate_conclusion(numeric_df, None, final_summary=True)

    return render_template(
        "visualization.html",
        conclusions=conclusions,
        final_conclusion=final_conclusion,
        images=image_dict
    )

@app.route('/uploads/<path:filename>')
def send_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)
