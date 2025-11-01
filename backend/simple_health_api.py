"""
Health Advisor API - MVP Simplificado
Versión para aprendizaje paso a paso
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llama_cpp import Llama
from typing import Optional
import os

# Crear la aplicación FastAPI
app = FastAPI(
    title="Health Advisor API",
    description="API para asesoramiento básico de salud",
    version="1.0.0"
)

# Variable global para el modelo (se carga una vez)
model = None

# ========================================
# MODELOS DE DATOS (Esquemas)
# ========================================

class HealthQuery(BaseModel):
    """Lo que el usuario envía"""
    symptoms: str  # Descripción de síntomas
    age: Optional[int] = None  # Edad (opcional)
    medical_history: Optional[str] = None  # Historial médico (opcional)
    
    class Config:
        # Ejemplo para la documentación automática
        json_schema_extra = {
            "example": {
                "symptoms": "Tengo dolor de cabeza y fiebre desde ayer",
                "age": 30,
                "medical_history": "Ninguna condición previa"
            }
        }

class HealthResponse(BaseModel):
    """Lo que la API responde"""
    recommendations: str  # Recomendaciones generadas
    urgency_level: str  # bajo, medio, alto
    disclaimer: str  # Aviso legal

# ========================================
# FUNCIONES AUXILIARES
# ========================================

def load_model():
    """Cargar el modelo de IA (solo una vez)"""
    global model
    
    if model is None:
        print("🔄 Cargando modelo... (esto puede tardar un minuto)")
        
        # Ruta al modelo
        model_path = "./models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
        
        # Verificar que existe
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"❌ No se encuentra el modelo en: {model_path}\n"
                "Por favor descarga el modelo primero."
            )
        
        # Cargar el modelo
        model = Llama(
            model_path=model_path,
            n_ctx=2048,  # Tamaño del contexto
            n_threads=4,  # Número de threads de CPU
            n_gpu_layers=0,  # 0 = solo CPU, aumenta si tienes GPU
            verbose=False  # No mostrar logs detallados
        )
        
        print("✅ Modelo cargado exitosamente!")
    
    return model

def determine_urgency(text: str) -> str:
    """Determinar nivel de urgencia basado en palabras clave"""
    text_lower = text.lower()
    
    # Palabras que indican urgencia alta
    high_urgency = [
        "emergencia", "emergency", "dolor pecho", "chest pain",
        "dificultad respirar", "breathing difficulty", "sangrado severo",
        "pérdida conciencia", "unconscious", "convulsión", "seizure"
    ]
    
    # Palabras que indican urgencia media
    medium_urgency = [
        "fiebre alta", "high fever", "vómito", "vomiting",
        "dolor intenso", "severe pain", "infección", "infection"
    ]
    
    # Verificar urgencia
    if any(keyword in text_lower for keyword in high_urgency):
        return "alto"
    elif any(keyword in text_lower for keyword in medium_urgency):
        return "medio"
    else:
        return "bajo"

def generate_response(query: HealthQuery) -> str:
    """Generar respuesta usando el modelo de IA"""
    
    # Cargar el modelo
    llm = load_model()
    
    # Construir el prompt (instrucciones para la IA)
    prompt = f"""[INST] Eres un asistente de información de salud. Un usuario describe estos síntomas:

Síntomas: {query.symptoms}
Edad: {query.age if query.age else "No especificada"}
Historial médico: {query.medical_history if query.medical_history else "Ninguno"}

Por favor proporciona:
1. Información educativa sobre estos síntomas
2. Recomendaciones generales de autocuidado
3. Cuándo buscar atención médica profesional

IMPORTANTE:
- NO diagnostiques enfermedades
- NO recetes medicamentos
- Recomienda consultar un profesional si es serio
- Sé claro, empático y conciso

Responde en español. [/INST]"""

    # Generar respuesta con la IA
    print("🤖 Generando respuesta...")
    
    response = llm(
        prompt,
        max_tokens=800,  # Máximo de tokens a generar
        temperature=0.7,  # Creatividad (0 = conservador, 1 = creativo)
        top_p=0.9,  # Diversidad de respuestas
        stop=["[INST]", "</s>", "[/INST]"],  # Tokens de parada
        echo=False  # No repetir el prompt en la respuesta
    )
    
    # Extraer el texto de la respuesta
    generated_text = response['choices'][0]['text'].strip()
    
    return generated_text

# ========================================
# ENDPOINTS (Rutas de la API)
# ========================================

@app.get("/")
async def root():
    """Endpoint raíz - información básica de la API"""
    return {
        "message": "🏥 Health Advisor API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "analyze": "/analyze (POST) - Analizar síntomas",
            "health": "/health (GET) - Estado de la API",
            "docs": "/docs - Documentación interactiva"
        }
    }

@app.get("/health")
async def health_check():
    """Verificar que la API está funcionando"""
    model_loaded = model is not None
    
    return {
        "status": "healthy" if model_loaded else "starting",
        "model_loaded": model_loaded
    }

@app.post("/analyze", response_model=HealthResponse)
async def analyze_symptoms(query: HealthQuery):
    """
    Endpoint principal: Analizar síntomas y generar recomendaciones
    
    Ejemplo de uso:
    POST /analyze
    {
        "symptoms": "dolor de garganta y tos",
        "age": 25
    }
    """
    
    try:
        # Validar que haya síntomas
        if not query.symptoms or len(query.symptoms.strip()) < 5:
            raise HTTPException(
                status_code=400,
                detail="Por favor describe tus síntomas con más detalle"
            )
        
        # Generar recomendaciones con IA
        recommendations = generate_response(query)
        
        # Determinar urgencia
        urgency = determine_urgency(query.symptoms + " " + recommendations)
        
        # Crear respuesta
        response = HealthResponse(
            recommendations=recommendations,
            urgency_level=urgency,
            disclaimer=(
                "⚠️ IMPORTANTE: Esta información es solo educativa y no sustituye "
                "una consulta médica profesional. Siempre consulte con un médico "
                "para diagnóstico y tratamiento adecuado."
            )
        )
        
        return response
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error al procesar la solicitud: {str(e)}"
        )

# ========================================
# INICIALIZACIÓN
# ========================================

@app.on_event("startup")
async def startup_event():
    """Se ejecuta cuando inicia la API"""
    print("\n" + "="*50)
    print("🚀 Iniciando Health Advisor API")
    print("="*50)
    print("📝 Cargando modelo de IA...")
    
    try:
        load_model()
        print("✅ API lista para recibir solicitudes!")
        print("📖 Documentación: http://localhost:8000/docs")
        print("="*50 + "\n")
    except Exception as e:
        print(f"❌ Error al cargar el modelo: {e}")
        print("La API funcionará pero sin el modelo cargado.")

# Para ejecutar:
# uvicorn main:app --reload --host 0.0.0.0 --port 8000