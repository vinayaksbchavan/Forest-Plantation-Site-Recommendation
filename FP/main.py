from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from fastapi import Request
import pandas as pd
import numpy as np
import json
import os
import pickle
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder
import folium
from folium import plugins
import io
import base64
from typing import Optional, Dict, List
import uvicorn

# Import the ML system
from plantation_system import PlantationSiteRecommender

app = FastAPI(title="Forest Plantation ML System", version="1.0.0")

# Create necessary directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Global state
recommender: Optional[PlantationSiteRecommender] = None
current_data: Optional[pd.DataFrame] = None
results_data: Optional[pd.DataFrame] = None
training_status = {"status": "idle", "message": "No training in progress"}


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main UI"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload CSV file with forest plantation data"""
    global current_data
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Save uploaded file
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Load and validate data
        current_data = pd.read_csv(file_path)
        
        # Check for required columns
        required_cols = ['latitude', 'longitude']
        missing_cols = [col for col in required_cols if col not in current_data.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Basic data info
        info = {
            "filename": file.filename,
            "rows": len(current_data),
            "columns": list(current_data.columns),
            "column_count": len(current_data.columns),
            "sample_data": current_data.head(5).to_dict('records')
        }
        
        return JSONResponse(content={
            "success": True,
            "message": f"File uploaded successfully. Loaded {len(current_data)} rows.",
            "data_info": info
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.post("/api/train")
async def train_model(background_tasks: BackgroundTasks):
    """Train the ML model"""
    global recommender, current_data, training_status
    
    if current_data is None:
        raise HTTPException(status_code=400, detail="Please upload a data file first")
    
    training_status = {"status": "training", "message": "Training started..."}
    
    try:
        # Initialize recommender
        recommender = PlantationSiteRecommender(expert_weight=0.9, ml_weight=0.1)
        
        # Check if tree_cover_loss column exists, if not create it
        if 'tree_cover_loss' not in current_data.columns:
            # Create synthetic target based on available features
            loss_probability = (
                (current_data.get('elevation', 0) > 2500) * 0.3 +
                (current_data.get('slope', 0) > 45) * 0.2 +
                (current_data.get('village_distance_km', 10) < 1) * 0.25 +
                (current_data.get('non_forest_pct', 0) > 70) * 0.3 +
                np.random.random(len(current_data)) * 0.2
            )
            current_data['tree_cover_loss'] = (loss_probability > 0.5).astype(int)
        
        # Train model
        recommender.train_ml_model(current_data)
        
        # Save model
        model_path = "models/recommender_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(recommender, f)
        
        training_status = {
            "status": "completed",
            "message": "Model training completed successfully",
            "metrics": recommender.performance_metrics
        }
        
        return JSONResponse(content={
            "success": True,
            "message": "Model trained successfully",
            "metrics": recommender.performance_metrics,
            "status": training_status
        })
    
    except Exception as e:
        training_status = {"status": "error", "message": str(e)}
        raise HTTPException(status_code=500, detail=f"Training error: {str(e)}")


@app.get("/api/training-status")
async def get_training_status():
    """Get current training status"""
    return JSONResponse(content=training_status)


@app.post("/api/clear")
async def clear_data():
    """Clear all data and reset the system"""
    global recommender, current_data, results_data, training_status
    
    recommender = None
    current_data = None
    results_data = None
    training_status = {"status": "idle", "message": "No training in progress"}
    
    # Clear uploaded files
    import glob
    for file in glob.glob("uploads/*.csv"):
        try:
            os.remove(file)
        except:
            pass
    
    # Clear models
    for file in glob.glob("models/*.pkl"):
        try:
            os.remove(file)
        except:
            pass
    
    return JSONResponse(content={
        "success": True,
        "message": "All data cleared successfully. You can now upload a new dataset."
    })


@app.post("/api/analyze")
async def analyze_data():
    """Perform data analysis and generate visualizations"""
    global current_data, recommender, results_data
    
    if current_data is None:
        raise HTTPException(status_code=400, detail="Please upload a data file first")
    
    if recommender is None or recommender.ml_model is None:
        raise HTTPException(status_code=400, detail="Please train the model first")
    
    try:
        # Calculate suitability scores
        results_data = recommender.calculate_final_suitability(current_data)
        
        # Generate analysis visualizations
        analysis_results = generate_analysis_plots(results_data)
        
        # Get statistics
        stats = {
            "total_sites": len(results_data),
            "suitability_distribution": results_data['suitability_category'].value_counts().to_dict(),
            "avg_final_score": float(results_data['final_score'].mean()),
            "avg_expert_score": float(results_data['expert_score'].mean()),
            "avg_ml_score": float(results_data['ml_score'].mean()),
            "high_suitable_count": int((results_data['suitability_category'] == 'High Suitability').sum()),
            "species_recommendations": results_data['recommended_species'].value_counts().head(10).to_dict()
        }
        
        return JSONResponse(content={
            "success": True,
            "statistics": stats,
            "plots": analysis_results
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


@app.post("/api/map")
async def generate_map():
    """Generate interactive map with site locations"""
    global results_data, current_data, recommender
    
    if recommender is None or recommender.ml_model is None:
        raise HTTPException(status_code=400, detail="Please train the model first")
    
    data_to_map = results_data if results_data is not None else current_data
    
    if data_to_map is None:
        raise HTTPException(status_code=400, detail="Please upload and analyze data first")
    
    try:
        # Create map centered on data
        center_lat = data_to_map['latitude'].mean()
        center_lon = data_to_map['longitude'].mean()
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=8,
            tiles='OpenStreetMap'
        )
        
        # Add marker cluster
        marker_cluster = plugins.MarkerCluster().add_to(m)
        
        # Color mapping for suitability
        color_map = {
            'High Suitability': 'green',
            'Medium Suitability': 'orange',
            'Low Suitability': 'yellow',
            'Largely Unsuitable': 'red'
        }
        
        # Add markers
        for idx, row in data_to_map.iterrows():
            if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                suitability = row.get('suitability_category', 'Unknown')
                color = color_map.get(suitability, 'gray')
                
                popup_html = f"""
                <div style="width: 200px;">
                    <h4>Site {idx}</h4>
                    <p><b>Suitability:</b> {suitability}</p>
                    <p><b>Final Score:</b> {row.get('final_score', 'N/A'):.2f}</p>
                    <p><b>Elevation:</b> {row.get('elevation', 'N/A'):.1f}m</p>
                    <p><b>Species:</b> {row.get('recommended_species', 'N/A')}</p>
                    <p><b>Survival Prob:</b> {row.get('survival_probability', 'N/A'):.1f}%</p>
                </div>
                """
                
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=5,
                    popup=folium.Popup(popup_html, max_width=300),
                    color=color,
                    fill=True,
                    fillColor=color,
                    fillOpacity=0.6
                ).add_to(marker_cluster)
        
        # Save map
        map_path = "static/site_map.html"
        m.save(map_path)
        
        return JSONResponse(content={
            "success": True,
            "map_path": "/static/site_map.html"
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Map generation error: {str(e)}")


@app.get("/api/performance")
async def get_performance():
    """Get model performance metrics"""
    global recommender, results_data
    
    if recommender is None or recommender.ml_model is None:
        raise HTTPException(status_code=400, detail="Please train the model first")
    
    if results_data is None:
        raise HTTPException(status_code=400, detail="Please run analysis first")
    
    try:
        # Get performance benchmarks
        benchmarks = recommender.get_performance_benchmarks(results_data)
        
        # Generate performance report
        report = recommender.generate_recommendations_report(results_data)
        
        # Create performance visualizations
        perf_plots = generate_performance_plots(results_data, recommender)
        
        return JSONResponse(content={
            "success": True,
            "benchmarks": benchmarks,
            "report": report,
            "plots": perf_plots
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Performance check error: {str(e)}")


@app.get("/api/download-results")
async def download_results():
    """Download analysis results as PDF with charts and performance metrics"""
    global results_data, recommender
    
    if recommender is None or recommender.ml_model is None:
        raise HTTPException(status_code=400, detail="Please train the model first")
    
    if results_data is None:
        raise HTTPException(status_code=400, detail="No results available. Please run analysis first.")
    
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        import plotly.graph_objects as go
        import plotly.express as px
        from io import BytesIO
        import base64
        
        # Create PDF buffer
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5*inch, bottomMargin=0.5*inch)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2d5016'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        story.append(Paragraph("Forest Plantation Analysis Report", title_style))
        story.append(Spacer(1, 0.2*inch))
        
        # Performance Metrics Section
        if recommender is not None:
            benchmarks = recommender.get_performance_benchmarks(results_data)
            report = recommender.generate_recommendations_report(results_data)
            
            story.append(Paragraph("Performance Metrics", styles['Heading2']))
            story.append(Spacer(1, 0.1*inch))
            
            # Create metrics table
            metrics_data = [
                ['Metric', 'Value'],
                ['ML Precision', f"{benchmarks['ml_precision']:.3f}"],
                ['ML Recall', f"{benchmarks['ml_recall']:.3f}"],
                ['ML Accuracy', f"{benchmarks['ml_accuracy']:.3f}"],
                ['High Suitability %', f"{benchmarks['high_suitable_pct']:.2f}%"],
                ['Medium Suitability %', f"{benchmarks['medium_suitable_pct']:.2f}%"],
                ['Low Suitability %', f"{benchmarks['low_suitable_pct']:.2f}%"],
            ]
            
            metrics_table = Table(metrics_data, colWidths=[3*inch, 2*inch])
            metrics_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4a7c2a')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            story.append(metrics_table)
            story.append(Spacer(1, 0.2*inch))
            
            # Performance Report
            story.append(Paragraph("Performance Report", styles['Heading2']))
            story.append(Spacer(1, 0.1*inch))
            report_style = ParagraphStyle(
                'ReportStyle',
                parent=styles['Normal'],
                fontSize=9,
                leading=12,
                alignment=TA_LEFT
            )
            # Split report into paragraphs
            for line in report.split('\n'):
                if line.strip():
                    story.append(Paragraph(line.strip(), report_style))
            story.append(PageBreak())
        
        # Statistics Section
        story.append(Paragraph("Data Statistics", styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        
        stats_data = [
            ['Statistic', 'Value'],
            ['Total Sites', f"{len(results_data):,}"],
            ['Average Final Score', f"{results_data['final_score'].mean():.2f}"],
            ['Average Expert Score', f"{results_data['expert_score'].mean():.2f}"],
            ['Average ML Score', f"{results_data['ml_score'].mean():.2f}"],
            ['High Suitable Sites', f"{(results_data['suitability_category'] == 'High Suitability').sum():,}"],
        ]
        
        stats_table = Table(stats_data, colWidths=[3*inch, 2*inch])
        stats_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4a7c2a')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        story.append(stats_table)
        story.append(PageBreak())
        
        # Generate plot images and add to PDF
        try:
            # Kaleido is used by plotly's to_image method automatically
            
            # Suitability Distribution
            suitability_counts = results_data['suitability_category'].value_counts()
            fig_pie = px.pie(
                values=suitability_counts.values,
                names=suitability_counts.index,
                title="Suitability Category Distribution"
            )
            fig_pie.update_layout(width=600, height=400)
            img_bytes = fig_pie.to_image(format="png", width=600, height=400)
            img_io = BytesIO(img_bytes)
            img_io.seek(0)
            img = Image(img_io, width=5*inch, height=3.33*inch)
            story.append(Paragraph("Suitability Distribution", styles['Heading2']))
            story.append(img)
            story.append(Spacer(1, 0.2*inch))
            
            # Score Distribution
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=results_data['final_score'], name='Final Score', opacity=0.7, nbinsx=30))
            fig_hist.add_trace(go.Histogram(x=results_data['expert_score'], name='Expert Score', opacity=0.7, nbinsx=30))
            fig_hist.add_trace(go.Histogram(x=results_data['ml_score'], name='ML Score', opacity=0.7, nbinsx=30))
            fig_hist.update_layout(
                title="Score Distributions",
                xaxis_title="Score",
                yaxis_title="Frequency",
                barmode='overlay',
                width=600,
                height=400
            )
            img_bytes = fig_hist.to_image(format="png", width=600, height=400)
            img_io = BytesIO(img_bytes)
            img_io.seek(0)
            img = Image(img_io, width=5*inch, height=3.33*inch)
            story.append(Paragraph("Score Distributions", styles['Heading2']))
            story.append(img)
            story.append(PageBreak())
            
            # Species Recommendations
            species_counts = results_data['recommended_species'].value_counts().head(10)
            fig_species = px.bar(
                x=species_counts.index,
                y=species_counts.values,
                title="Top 10 Recommended Species",
                labels={'x': 'Species', 'y': 'Count'}
            )
            fig_species.update_layout(width=600, height=400)
            img_bytes = fig_species.to_image(format="png", width=600, height=400)
            img_io = BytesIO(img_bytes)
            img_io.seek(0)
            img = Image(img_io, width=5*inch, height=3.33*inch)
            story.append(Paragraph("Top 10 Recommended Species", styles['Heading2']))
            story.append(img)
            
        except Exception as e:
            print(f"Error adding charts to PDF: {str(e)}")
            story.append(Paragraph(f"Note: Charts could not be generated. Error: {str(e)}", styles['Normal']))
        
        # Build PDF
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        # Return PDF as response
        return Response(
            content=pdf_bytes,
            media_type='application/pdf',
            headers={"Content-Disposition": "attachment; filename=plantation_analysis_report.pdf"}
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation error: {str(e)}")


def generate_analysis_plots(data: pd.DataFrame) -> Dict:
    """Generate Plotly plots for data analysis"""
    plots = {}
    
    try:
        # 1. Suitability Distribution Pie Chart
        suitability_counts = data['suitability_category'].value_counts()
        fig_pie = px.pie(
            values=suitability_counts.values,
            names=suitability_counts.index,
            title="Suitability Category Distribution"
        )
        plots['suitability_distribution'] = json.dumps(fig_pie, cls=PlotlyJSONEncoder)
        
        # 2. Score Distribution Histogram
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=data['final_score'], name='Final Score', opacity=0.7, nbinsx=30))
        fig_hist.add_trace(go.Histogram(x=data['expert_score'], name='Expert Score', opacity=0.7, nbinsx=30))
        fig_hist.add_trace(go.Histogram(x=data['ml_score'], name='ML Score', opacity=0.7, nbinsx=30))
        fig_hist.update_layout(
            title="Score Distributions",
            xaxis_title="Score",
            yaxis_title="Frequency",
            barmode='overlay'
        )
        plots['score_distribution'] = json.dumps(fig_hist, cls=PlotlyJSONEncoder)
        
        # 3. Elevation vs Suitability
        fig_scatter = px.scatter(
            data,
            x='elevation',
            y='final_score',
            color='suitability_category',
            size='soil_depth',
            hover_data=['recommended_species', 'survival_probability'],
            title="Elevation vs Suitability Score"
        )
        plots['elevation_suitability'] = json.dumps(fig_scatter, cls=PlotlyJSONEncoder)
        
        # 4. Species Recommendations Bar Chart
        species_counts = data['recommended_species'].value_counts().head(10)
        fig_species = px.bar(
            x=species_counts.index,
            y=species_counts.values,
            title="Top 10 Recommended Species",
            labels={'x': 'Species', 'y': 'Count'}
        )
        plots['species_recommendations'] = json.dumps(fig_species, cls=PlotlyJSONEncoder)
        
        # 5. Survival Probability Distribution
        if 'survival_probability' in data.columns:
            fig_survival = px.histogram(
                data,
                x='survival_probability',
                nbins=30,
                title="Survival Probability Distribution"
            )
            plots['survival_distribution'] = json.dumps(fig_survival, cls=PlotlyJSONEncoder)
        
        # 6. Correlation Heatmap (numeric columns only)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = data[numeric_cols].corr()
            fig_heatmap = px.imshow(
                corr_matrix,
                title="Feature Correlation Heatmap",
                aspect="auto"
            )
            plots['correlation_heatmap'] = json.dumps(fig_heatmap, cls=PlotlyJSONEncoder)
        
    except Exception as e:
        print(f"Error generating plots: {str(e)}")
    
    return plots


def generate_performance_plots(data: pd.DataFrame, recommender: PlantationSiteRecommender) -> Dict:
    """Generate performance visualization plots"""
    plots = {}
    
    try:
        # 1. Expert vs ML Score Scatter
        fig_scatter = px.scatter(
            data,
            x='expert_score',
            y='ml_score',
            color='suitability_category',
            title="Expert Score vs ML Score Correlation",
            labels={'expert_score': 'Expert Score', 'ml_score': 'ML Score'}
        )
        plots['expert_ml_correlation'] = json.dumps(fig_scatter, cls=PlotlyJSONEncoder)
        
        # 2. Feature Importance (if available)
        if recommender.ml_model is not None and hasattr(recommender.ml_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': recommender.feature_columns,
                'importance': recommender.ml_model.feature_importances_
            }).sort_values('importance', ascending=True).tail(15)
            
            fig_importance = px.bar(
                importance_df,
                x='importance',
                y='feature',
                orientation='h',
                title="Top 15 Feature Importances"
            )
            plots['feature_importance'] = json.dumps(fig_importance, cls=PlotlyJSONEncoder)
        
        # 3. Suitability by Risk Level
        if 'landslide_risk' in data.columns:
            risk_suitability = data.groupby(['landslide_risk', 'suitability_category']).size().reset_index(name='count')
            fig_risk = px.bar(
                risk_suitability,
                x='landslide_risk',
                y='count',
                color='suitability_category',
                title="Suitability Distribution by Landslide Risk",
                barmode='group'
            )
            plots['risk_analysis'] = json.dumps(fig_risk, cls=PlotlyJSONEncoder)
        
    except Exception as e:
        print(f"Error generating performance plots: {str(e)}")
    
    return plots


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
