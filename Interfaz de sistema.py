# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 10:05:26 2025

@author: juanf
"""


import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from datetime import datetime
import os
import random
import requests
import json
import re

# Importar transformers 
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠ Transformers no disponible. Instala: pip install transformers torch")

class SistemaNeumoniaAvanzado:
    def __init__(self, root):
        self.root = root
        self.root.title("🧠 Sistema Inteligente Avanzado - Detección de Neumonía + IA")
        self.root.geometry("1400x800")
        self.root.configure(bg="#1a1a2e")
        
        self.modelo = None
        self.imagen_actual = None
        self.modelo_cargado_auto = False
        
        # Sistemas de IA
        self.nlp_pipeline = None
        self.sentiment_analyzer = None
        self.qa_pipeline = None
        
        # Cargar modelos
        self.cargar_modelo_automatico()
        self.cargar_transformers()
        
        # Sistema de flujos conversacionales
        self.estado_conversacion = {
            'flujo_actual': None,
            'paso_actual': 0,
            'datos_usuario': {},
            'esperando_respuesta': False
        }
        
        self.crear_interfaz()
        self.iniciar_conversacion()

    def cargar_transformers(self):
        """Carga modelos de transformers para NLP"""
        if not TRANSFORMERS_AVAILABLE:
            return
            
        try:
            # Pipeline para análisis de sentimiento en español
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment"
            )
            
            # Pipeline para pregunta-respuesta en español
            self.qa_pipeline = pipeline(
                "question-answering",
                model="mrm8488/bert-small-finetuned-squadv2"
            )
            
            print("✅ Transformers cargados exitosamente")
            
        except Exception as e:
            print(f"⚠ Error cargando transformers: {e}")

    def analizar_sentimiento_usuario(self, texto):
        """Analiza el sentimiento del usuario usando transformers"""
        if not self.sentiment_analyzer:
            return None
            
        try:
            resultado = self.sentiment_analyzer(texto[:512])
            return resultado[0]
        except Exception as e:
            print(f"Error en análisis de sentimiento: {e}")
            return None

    def responder_pregunta_medica(self, pregunta, contexto=None):
        """Responde preguntas médicas usando el modelo de QA"""
        if not self.qa_pipeline:
            return None
            
        # Contexto médico sobre neumonía
        contexto_neumonia = """
        La neumonía es una infección que inflama los sacos de aire en uno o ambos pulmones. 
        Los sacos de aire pueden llenarse de líquido o pus, causando tos con flema, fiebre, escalofríos y dificultad para respirar.
        La neumonía puede ser causada por bacterias, virus u hongos. La neumonía bacteriana se trata con antibióticos.
        Los síntomas incluyen tos, fiebre, escalofríos, dificultad para respirar, dolor en el pecho, fatiga y náuseas.
        La neumonía viral suele mejorar por sí sola, pero la bacteriana requiere tratamiento con antibióticos.
        Las vacunas pueden prevenir algunos tipos de neumonía. La neumonía puede ser grave en bebés, adultos mayores y personas con sistemas inmunitarios débiles.
        El diagnóstico se realiza mediante radiografía de tórax, análisis de sangre y cultivo de esputo.
        El tratamiento depende de la causa: antibióticos para bacteriana, antivirales para viral, y antimicóticos para fúngica.
        La recuperación puede tomar de una a tres semanas. Las complicaciones pueden incluir insuficiencia respiratoria y sepsis.
        """
        
        try:
            resultado = self.qa_pipeline(
                question=pregunta,
                context=contexto or contexto_neumonia,
                max_answer_len=200,
                handle_impossible_answer=True
            )
            
            if resultado['score'] > 0.1:  # Umbral mínimo de confianza
                return resultado['answer']
            else:
                return None
                
        except Exception as e:
            print(f"Error en QA: {e}")
            return None

    def procesar_lenguaje_natural(self, mensaje):
        """Procesa mensajes en lenguaje natural usando transformers"""
        mensaje_lower = mensaje.lower()
        
        # Primero intentar con el modelo de QA
        if self.qa_pipeline:
            respuesta_qa = self.responder_pregunta_medica(mensaje)
            if respuesta_qa:
                return f"**Basado en información médica:**\n\n{respuesta_qa}\n\n*Esta es una respuesta automática. Siempre consulta con un médico para diagnóstico preciso.*"
        
        # Análisis de sentimiento para respuestas empáticas
        if self.sentiment_analyzer:
            analisis = self.analizar_sentimiento_usuario(mensaje)
            if analisis and analisis['label'] in ['1 star', '2 stars']:
                return self.generar_respuesta_empatia(mensaje, analisis)

        # Detección de palabras clave mejorada
        patrones = {
            'dolor_pecho': ['dolor en el pecho', 'me duele el pecho', 'opresión en el pecho', 'presión en el pecho'],
            'dificultad_respirar': ['no puedo respirar', 'me falta el aire', 'dificultad para respirar', 'ahogo', 'disnea'],
            'fiebre_alta': ['fiebre alta', 'mucha fiebre', 'calentura fuerte', 'temperatura alta'],
            'medicamento': ['qué tomar', 'medicamento', 'antibiótico', 'pastilla', 'tratamiento'],
            'contagio': ['contagioso', 'contagiar', 'transmitir', 'contagio'],
            'recuperacion': ['cuánto dura', 'mejorar', 'recuperar', 'tiempo de cura', 'cuánto tarda'],
            'sintomas': ['síntomas', 'cómo saber', 'cómo detectar', 'señales'],
            'prevencion': ['prevenir', 'evitar', 'cómo no contagiarse'],
            'vacuna': ['vacuna', 'vacunación', 'inyección'],
            'diagnostico': ['cómo se diagnostica', 'cómo saber si tengo', 'diagnóstico'],
            'causas': ['por qué da', 'causas', 'origen']
        }
        
        for clave, palabras in patrones.items():
            if any(palabra in mensaje_lower for palabra in palabras):
                return self.generar_respuesta_especifica(clave, mensaje)
        
        return None

    def generar_respuesta_empatia(self, mensaje, analisis_sentimiento):
        """Genera respuestas empáticas usando análisis de sentimiento"""
        if analisis_sentimiento['label'] in ['1 star', '2 stars']:
            return "Lamento escuchar que estás tan preocupado. 🫂 Los síntomas respiratorios pueden ser angustiantes, pero es importante mantener la calma. ¿Quieres que evaluemos tus síntomas paso a paso o prefieres información específica sobre algo?"
        
        respuestas_empatia = [
            "Entiendo que esto debe ser preocupante para ti. Voy a ayudarte a entender mejor tu situación.",
            "Parece que estás pasando por un momento difícil. Estoy aquí para orientarte y brindarte información útil.",
            "Comprendo tu preocupación. La salud respiratoria es muy importante y haremos lo posible por aclarar tus dudas.",
        ]
        
        return random.choice(respuestas_empatia)

    def generar_respuesta_especifica(self, categoria, mensaje_original):
        """Genera respuestas específicas basadas en categorías detectadas"""
        respuestas = {
            'dolor_pecho': """
**SOBRE EL DOLOR EN EL PECHO** 💔

El dolor torácico en neumonía suele ser:
• **Agudo** y punzante
• Empeora al respirar profundamente o toser
• Puede sentirse como opresión

**🚨 BUSCA ATENCIÓN INMEDIATA SI:**
• El dolor es severo y constante
• Se irradia al brazo, cuello o mandíbula
• Va acompañado de dificultad respiratoria grave

**Causas comunes además de neumonía:**
• Problemas musculares o costocondritis
• Reflujo gastroesofágico
• Ansiedad o ataques de pánico
• Problemas cardíacos (requiere descarte urgente)""",

            'dificultad_respirar': """
**DIFICULTAD RESPIRATORIA** 🫁

**En neumonía, la dificultad respiratoria ocurre porque:**
• Los sacos de aire se llenan de líquido
• El intercambio de oxígeno se dificulta
• La inflamación reduce la capacidad pulmonar

**🚨 SEÑALES DE EMERGENCIA:**
• Incapacidad para hablar por falta de aire
• Labios o uñas azuladas
• Confusión o mareo severo
• Respiración muy rápida (>30 respiraciones/minuto)

**Posiciones que pueden ayudar:**
• Sentado inclinado hacia adelante
• Con apoyabrazos para facilitar la respiración""",

            'fiebre_alta': """
**FIEBRE EN NEUMONÍA** 🌡️

**Características típicas:**
• Fiebre alta (38.5°C - 40°C)
• Escalofríos y sudoración
• Puede ser intermitente

**Manejo en casa (si es leve):**
• Hidratación abundante
• Reposo absoluto
• Paños húmedos en frente y muñecas
• Baños con agua tibia (no fría)

**🚨 CUÁNDO BUSCAR AYUDA URGENTE:**
• Fiebre >39.5°C que no responde a medicamentos
• Fiebre que dura más de 3 días
• Convulsiones o confusión con fiebre""",

            'medicamento': """
**TRATAMIENTO MEDICAMENTOSO** 💊

**⚠️ IMPORTANTE: NO TE AUTOMEDIQUES**

**Para neumonía bacteriana:**
• Antibióticos específicos (solo con receta médica)
• El tratamiento completo dura 7-14 días
• No suspender aunque te sientas mejor

**Para síntomas:**
• Antitérmicos para fiebre (bajo supervisión médica)
• Analgésicos para el dolor
• Expectorantes para la tos con flema

**🚨 Los antibióticos NO funcionan para neumonía viral**""",

            'contagio': """
**CONTAGIO DE NEUMONÍA** 🦠

**¿Cómo se contagia?**
• Por gotitas respirarias (tos, estornudos)
• Contacto con superficies contaminadas
• Por autoinoculación (tocarse ojos/nariz con manos sucias)

**Período de contagio:**
• **Bacteriana:** 24-48 horas después de iniciar antibióticos
• **Viral:** Mientras persistan los síntomas
• **Fúngica:** Generalmente no contagiosa

**Medidas de prevención:**
• Uso de mascarilla si estás enfermo
• Lavado frecuente de manos
• Cubrirse al toser/estornudar
• Ventilación de espacios""",

            'recuperacion': """
**RECUPERACIÓN Y CONVALECENCIA** ⏳

**Tiempos aproximados:**
• **Mejora inicial:** 2-3 días con tratamiento adecuado
• **Recuperación completa:** 2-3 semanas
• **Tos residual:** Puede durar varias semanas

**Durante la recuperación:**
• Descanso adecuado (no retomar actividades muy pronto)
• Hidratación abundante
• Alimentación nutritiva
• Ejercicios respiratorios suaves

**Señales de mejoría:**
• Disminución de la fiebre
• Mayor facilidad para respirar
• Retorno del apetito
• Más energía""",

            'sintomas': """
**SÍNTOMAS DE NEUMONÍA** 🤒

**Síntomas principales:**
• **Tos:** Con flema (verdosa/amarillenta) o seca
• **Fiebre:** Alta con escalofríos
• **Dificultad respiratoria:** Desde leve a severa
• **Dolor torácico:** Al respirar o toser

**Síntomas adicionales:**
• Fatiga extrema y debilidad
• Sudoración excesiva
• Confusión (especialmente en adultos mayores)
• Náuseas, vómitos o diarrea

**¿Quieres que evaluemos tus síntomas específicos? Escribe '1'**""",

            'prevencion': """
**PREVENCIÓN DE NEUMONÍA** 🛡️

**Vacunas disponibles:**
• **Neumocócica:** Para niños, adultos mayores y grupos de riesgo
• **Influenza:** Anual, previene neumonía viral secundaria
• **COVID-19:** Previene formas graves que pueden derivar en neumonía

**Hábitos protectores:**
• No fumar (el tabaquismo daña las defensas pulmonares)
• Lavado de manos frecuente
• Alimentación balanceada rica en vitaminas
• Ejercicio regular moderado
• Control adecuado de enfermedades crónicas""",

            'vacuna': """
**VACUNAS CONTRA NEUMONÍA** 💉

**Vacuna neumocócica conjugada (PCV13):**
• Protege contra 13 tipos de bacterias neumocócicas
• Esquema en niños y adultos con condiciones especiales

**Vacuna neumocócica polisacárida (PPSV23):**
• Protege contra 23 tipos
• Para adultos mayores y grupos de riesgo

**Efectividad:**
• Reducen el riesgo de neumonía neumocócica
• Disminuyen la gravedad si contraes la enfermedad
• Protegen contra formas invasivas

**Consulta con tu médico sobre el esquema adecuado para ti.**""",

            'diagnostico': """
**DIAGNÓSTICO DE NEUMONÍA** 🩺

**Métodos diagnósticos:**
1. **Examen físico:** Sonidos respiratorios anormales (crepitantes)
2. **Radiografía de tórax:** Muestra opacidades e infiltrados
3. **Análisis de sangre:** Leucocitos elevados, marcadores inflamatorios
4. **Cultivo de esputo:** Identifica el microorganismo causante
5. **Oximetría de pulso:** Mide el nivel de oxígeno en sangre

**Este sistema analiza radiografías, pero el diagnóstico definitivo lo debe hacer un médico**""",

            'causas': """
**CAUSAS DE NEUMONÍA** 🔍

**Por microorganismos:**
• **Bacterias:** Streptococcus pneumoniae (más común), Haemophilus influenzae
• **Virus:** Influenza, RSV, SARS-CoV-2, Adenovirus
• **Hongos:** En personas inmunodeprimidas o regiones específicas

**Factores de riesgo:**
• Edad (menores de 2, mayores de 65)
• Hospitalizaciones recientes
• Enfermedades crónicas (EPOC, diabetes, cardíacas)
• Tabaquismo
• Sistema inmune debilitado"""
        }
        
        return respuestas.get(categoria, "Gracias por tu pregunta. ¿Podrías ser más específico sobre qué información necesitas?")

    def crear_interfaz(self):
        """Interfaz mejorada con sección de IA"""
        # Título principal
        frame_titulo = tk.Frame(self.root, bg="#0f3460", height=80)
        frame_titulo.pack(fill=tk.X, pady=(0, 10))
        frame_titulo.pack_propagate(False)
        
        titulo = tk.Label(
            frame_titulo, 
            text="🧠 SISTEMA AVANZADO - DETECCIÓN DE NEUMONÍA + TRANSFORMERS",
            font=("Segoe UI", 16, "bold"), 
            bg="#0f3460", 
            fg="white"
        )
        titulo.pack(expand=True, pady=10)
        
        # Indicador de transformers
        estado_ia = "✅ Transformers Activados" if TRANSFORMERS_AVAILABLE else "⚠ Transformers No Disponibles"
        color_ia = "#51cf66" if TRANSFORMERS_AVAILABLE else "#f59e0b"
        
        lbl_ia = tk.Label(
            frame_titulo,
            text=estado_ia,
            font=("Segoe UI", 9),
            bg="#0f3460",
            fg=color_ia
        )
        lbl_ia.pack(side=tk.RIGHT, padx=20)
        
        # Frame principal
        frame_principal = tk.Frame(self.root, bg="#1a1a2e")
        frame_principal.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        # Panel izquierdo - Detector
        frame_detector = tk.Frame(frame_principal, bg="#16213e", bd=2, relief=tk.RIDGE)
        frame_detector.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        
        self.crear_panel_detector(frame_detector)
        
        # Panel derecho - Chatbot
        frame_chatbot = tk.Frame(frame_principal, bg="#16213e", bd=2, relief=tk.RIDGE)
        frame_chatbot.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))
        
        self.crear_panel_chatbot(frame_chatbot)

    def crear_panel_detector(self, parent):
        """Panel del detector"""
        tk.Label(
            parent, 
            text="🔬 ANALIZADOR INTELIGENTE DE RADIOGRAFÍAS",
            font=("Segoe UI", 14, "bold"), 
            bg="#16213e", 
            fg="#00d4ff"
        ).pack(pady=15)
        
        # Estado del modelo
        estado_texto = "✅ Modelo cargado y listo" if self.modelo_cargado_auto else "⚠ Modelo no cargado"
        estado_color = "#51cf66" if self.modelo_cargado_auto else "#ff6b6b"
        
        self.lbl_estado = tk.Label(
            parent,
            text=estado_texto,
            font=("Segoe UI", 10),
            bg="#16213e",
            fg=estado_color
        )
        self.lbl_estado.pack(pady=5)
        
        # Área de imagen
        self.frame_imagen = tk.Frame(parent, bg="#0f3460", bd=3, relief=tk.SUNKEN)
        self.frame_imagen.pack(pady=15, padx=20)
        
        self.lbl_imagen = tk.Label(
            self.frame_imagen,
            text="🖼️\n\nCarga una radiografía\npara análisis\n\nFormatos: JPG, PNG, JPEG",
            font=("Segoe UI", 11),
            bg="#0f3460",
            fg="#94a3b8",
            width=35,
            height=12
        )
        self.lbl_imagen.pack(padx=10, pady=10)
        
        # Botones de acción
        frame_botones = tk.Frame(parent, bg="#16213e")
        frame_botones.pack(pady=10)
        
        self.btn_cargar_img = tk.Button(
            frame_botones,
            text=" Cargar Radiografía",
            command=self.cargar_imagen,
            font=("Segoe UI", 11, "bold"),
            bg="#0ea5e9",
            fg="white",
            cursor="hand2",
            relief=tk.FLAT,
            padx=20,
            pady=10,
            state=tk.NORMAL if self.modelo_cargado_auto else tk.DISABLED
        )
        self.btn_cargar_img.pack(side=tk.LEFT, padx=5)
        
        self.btn_analizar = tk.Button(
            frame_botones,
            text=" ANALIZAR IMAGEN",
            command=self.analizar_imagen,
            font=("Segoe UI", 11, "bold"),
            bg="#f59e0b",
            fg="white",
            cursor="hand2",
            relief=tk.FLAT,
            padx=25,
            pady=10,
            state=tk.DISABLED
        )
        self.btn_analizar.pack(side=tk.LEFT, padx=5)
        
        # Resultados
        frame_resultados = tk.Frame(parent, bg="#0f3460", bd=2, relief=tk.GROOVE)
        frame_resultados.pack(pady=15, padx=20, fill=tk.X)
        
        tk.Label(
            frame_resultados,
            text="RESULTADO DEL ANÁLISIS",
            font=("Segoe UI", 12, "bold"),
            bg="#0f3460",
            fg="#94a3b8"
        ).pack(pady=8)
        
        self.lbl_resultado = tk.Label(
            frame_resultados,
            text="Esperando análisis...",
            font=("Segoe UI", 14, "bold"),
            bg="#0f3460",
            fg="white"
        )
        self.lbl_resultado.pack(pady=5)
        
        self.lbl_confianza = tk.Label(
            frame_resultados,
            text="",
            font=("Segoe UI", 11),
            bg="#0f3460",
            fg="#cbd5e1"
        )
        self.lbl_confianza.pack(pady=5)
        
        # Información adicional
        frame_info = tk.Frame(parent, bg="#16213e")
        frame_info.pack(pady=10, padx=20, fill=tk.X)
        
        info_text = "💡 **Consejo:** Para mejores resultados, usa radiografías frontales de tórax con buena calidad de imagen."
        lbl_info = tk.Label(
            frame_info,
            text=info_text,
            font=("Segoe UI", 9),
            bg="#16213e",
            fg="#94a3b8",
            wraplength=400,
            justify=tk.LEFT
        )
        lbl_info.pack()

    def crear_panel_chatbot(self, parent):
        """Panel del chatbot con menús guiados"""
        tk.Label(
            parent, 
            text="🤖 ASISTENTE VIRTUAL",
            font=("Segoe UI", 14, "bold"), 
            bg="#16213e", 
            fg="#00d4ff"
        ).pack(pady=15)
        
        # Área de chat
        frame_chat = tk.Frame(parent, bg="#0f3460", bd=2, relief=tk.SUNKEN)
        frame_chat.pack(padx=15, pady=(0, 10), fill=tk.BOTH, expand=True)
        
        self.chat_area = scrolledtext.ScrolledText(
            frame_chat,
            wrap=tk.WORD,
            width=50,
            height=25,
            font=("Segoe UI", 10),
            bg="#1e293b",
            fg="#e2e8f0",
            insertbackground="white",
            padx=15,
            pady=15,
            relief=tk.FLAT
        )
        self.chat_area.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.chat_area.config(state=tk.DISABLED)
        
        # Frame de entrada
        frame_entrada = tk.Frame(parent, bg="#16213e")
        frame_entrada.pack(fill=tk.X, padx=15, pady=10)
        
        self.entrada = tk.Entry(
            frame_entrada,
            font=("Segoe UI", 11),
            bg="#1e293b",
            fg="white",
            insertbackground="white",
            relief=tk.FLAT
        )
        self.entrada.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.entrada.bind("<Return>", lambda e: self.procesar_respuesta_usuario())
        
        btn_enviar = tk.Button(
            frame_entrada,
            text=" Enviar",
            command=self.procesar_respuesta_usuario,
            font=("Segoe UI", 10, "bold"),
            bg="#0ea5e9",
            fg="white",
            cursor="hand2",
            relief=tk.FLAT,
            padx=20,
            pady=8
        )
        btn_enviar.pack(side=tk.RIGHT)
        
        # Botones de menú principal
        frame_menu = tk.Frame(parent, bg="#16213e")
        frame_menu.pack(fill=tk.X, padx=15, pady=5)
        
        opciones_menu = [
            ("1️ Síntomas", self.iniciar_flujo_sintomas),
            ("2️ Analizar", self.guia_analisis_imagen),
            ("3️ Información", self.mostrar_info_general),
            ("4️ Emergencia", self.mostrar_info_emergencia),
            ("5️ Menú", self.mostrar_menu_principal)
        ]
        
        for texto, comando in opciones_menu:
            btn = tk.Button(
                frame_menu,
                text=texto,
                command=comando,
                font=("Segoe UI", 9),
                bg="#533483",
                fg="white",
                cursor="hand2",
                relief=tk.FLAT,
                padx=8,
                pady=6
            )
            btn.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

    def iniciar_conversacion(self):
        """Inicia la conversación con menú principal"""
        mensaje_bienvenida = """
¡Bienvenido al Sistema Avanzado de Detección de Neumonía! 🏥

Soy tu asistente virtual con **Transformers** de Hugging Face. Puedo entender lenguaje natural y responder tus preguntas médicas.

**¿Qué te gustaría hacer?**

1️ **EVALUAR SÍNTOMAS** - Analizo tus síntomas
2️ **ANALIZAR IMAGEN** - Guía para analizar una radiografía  
3️ **INFORMACIÓN GENERAL** - Todo sobre neumonía
4️ **EMERGENCIA** - Señales de alerta y qué hacer
5️ **MENÚ** - Volver a este menú

** Puedes preguntarme libremente sobre:**
• Síntomas específicos
• Tratamientos y medicamentos  
• Tiempos de recuperación
• Prevención y vacunas
• Cualquier duda médica relacionada

**Ejemplos:** "¿Qué antibióticos se usan para neumonía?", "¿Cuánto dura la fiebre?", etc."""

        if TRANSFORMERS_AVAILABLE:
            mensaje_bienvenida += "\n\n🧠 **TRANSFORMERS ACTIVADOS**"
        else:
            mensaje_bienvenida += "\n\n⚠ **MODO BÁSICO** - Transformers no disponibles, usando respuestas predefinidas"
        
        self.agregar_mensaje_chat("Asistente IA", mensaje_bienvenida, "#00d4ff")
        self.estado_conversacion['flujo_actual'] = 'menu_principal'

    def agregar_mensaje_chat(self, emisor, mensaje, color):
        """Agrega mensaje al chat con formato"""
        self.chat_area.config(state=tk.NORMAL)
        
        timestamp = datetime.now().strftime("%H:%M")
        
        if self.chat_area.get("1.0", tk.END).strip():
            self.chat_area.insert(tk.END, "\n" + "─" * 60 + "\n", "separador")
        
        self.chat_area.insert(tk.END, f"[{timestamp}] ", "timestamp")
        self.chat_area.insert(tk.END, f"{emisor}\n", "emisor")
        self.chat_area.insert(tk.END, f"{mensaje}\n", "mensaje")
        
        self.chat_area.tag_config("timestamp", foreground="#64748b", font=("Segoe UI", 8))
        self.chat_area.tag_config("emisor", foreground=color, font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("mensaje", foreground="#e2e8f0", font=("Segoe UI", 10))
        
        self.chat_area.config(state=tk.DISABLED)
        self.chat_area.see(tk.END)

    def procesar_respuesta_usuario(self):
        """Procesa la respuesta del usuario con transformers"""
        mensaje = self.entrada.get().strip()
        if not mensaje:
            return
        
        self.agregar_mensaje_chat("Tú", mensaje, "#f59e0b")
        self.entrada.delete(0, tk.END)
        
        # Procesamiento con transformers primero
        respuesta_ia = self.procesar_lenguaje_natural(mensaje)
        
        if respuesta_ia:
            self.agregar_mensaje_chat("Asistente IA", respuesta_ia, "#00d4ff")
            return
        
        mensaje_lower = mensaje.lower()
        
        # Procesar según flujo actual
        if self.estado_conversacion['flujo_actual'] == 'menu_principal':
            self.procesar_menu_principal(mensaje_lower)
        elif self.estado_conversacion['flujo_actual'] == 'sintomas':
            self.procesar_flujo_sintomas(mensaje_lower)
        elif self.estado_conversacion['flujo_actual'] == 'analisis':
            self.procesar_flujo_analisis(mensaje_lower)
        else:
            self.procesar_mensaje_libre(mensaje_lower)

    def procesar_menu_principal(self, mensaje):
        """Procesa selecciones del menú principal"""
        opciones = {
            '1': self.iniciar_flujo_sintomas,
            'sintoma': self.iniciar_flujo_sintomas,
            'evaluar': self.iniciar_flujo_sintomas,
            '2': self.guia_analisis_imagen,
            'analizar': self.guia_analisis_imagen,
            'imagen': self.guia_analisis_imagen,
            'radiografía': self.guia_analisis_imagen,
            '3': self.mostrar_info_general,
            'informacion': self.mostrar_info_general,
            'info': self.mostrar_info_general,
            '4': self.mostrar_info_emergencia,
            'emergencia': self.mostrar_info_emergencia,
            'urgente': self.mostrar_info_emergencia,
            '5': self.mostrar_menu_principal,
            'menu': self.mostrar_menu_principal
        }
        
        for clave, funcion in opciones.items():
            if clave in mensaje:
                funcion()
                return
        
        # Si no coincide, mostrar ayuda
        self.mostrar_ayuda_menu()

    def mostrar_menu_principal(self):
        """Muestra el menú principal"""
        self.estado_conversacion['flujo_actual'] = 'menu_principal'
        self.iniciar_conversacion()

    def mostrar_ayuda_menu(self):
        """Muestra ayuda cuando no se entiende el comando"""
        mensaje = """
No entendí tu selección. Por favor elige una opción:

**1️** - Evaluar síntomas con IA  
**2️** - Analizar radiografía
**3️** - Información general
**4️** - Emergencia
**5️** - Ver menú otra vez

**💡 Tip:** También puedes escribir preguntas libres como:
• "¿Qué medicamentos se usan para neumonía?"
• "¿Cuánto tiempo dura la recuperación?"
• "¿Es contagiosa la neumonía?"""
        
        self.agregar_mensaje_chat("Asistente IA", mensaje, "#00d4ff")

    def iniciar_flujo_sintomas(self):
        """Inicia el flujo de evaluación de síntomas con IA"""
        self.estado_conversacion.update({
            'flujo_actual': 'sintomas',
            'paso_actual': 1,
            'datos_usuario': {'sintomas': []},
            'esperando_respuesta': True
        })
        
        mensaje = """
**EVALUACIÓN INTELIGENTE DE SÍNTOMAS** 🤒

Voy a hacerte algunas preguntas para evaluar tu situación. Responde con la mayor claridad posible.

**Paso 1 de 3:** 
¿Qué síntomas específicos estás experimentando?

**Ejemplos detallados:**
• **Tos:** ¿Es seca o con flema? ¿De qué color?
• **Fiebre:** ¿Has tomado tu temperatura? ¿Cuánto marca?
• **Respiración:** ¿Te falta el aire al reposo o al moverte?
• **Dolor:** ¿Dónde exactamente y qué tipo de dolor?
• **Otros:** Cansancio, sudoración, escalofríos, etc.

**Describe todo lo que sientes:**"""
        
        self.agregar_mensaje_chat("Asistente IA", mensaje, "#00d4ff")

    def procesar_flujo_sintomas(self, mensaje):
        """Procesa el flujo de síntomas paso a paso con IA"""
        paso = self.estado_conversacion['paso_actual']
        
        if paso == 1:
            # Analizar sentimiento del usuario
            analisis_sentimiento = self.analizar_sentimiento_usuario(mensaje)
            
            # Guardar síntomas
            self.estado_conversacion['datos_usuario']['sintomas'] = mensaje
            self.estado_conversacion['paso_actual'] = 2
            
            respuesta = """
**Paso 2 de 3:**
¿Desde cuándo comenzaron estos síntomas?

• **Horas** (menos de 24 horas)
• **Días** (1-7 días)  
• **Semanas** (más de 1 semana)

**Sé específico:** "3 días, comenzó el martes por la noche" """
            
            self.agregar_mensaje_chat("Asistente IA", respuesta, "#00d4ff")
            
        elif paso == 2:
            # Guardar tiempo
            self.estado_conversacion['datos_usuario']['tiempo'] = mensaje
            self.estado_conversacion['paso_actual'] = 3
            
            respuesta = """
**Paso 3 de 3:**
¿Tienes alguno de estos factores?

• **Fumador** (actual o ex-fumador)
• **Enfermedades crónicas** (diabetes, EPOC, asma, cardíacas)
• **Edad** (mayor de 65 o menor de 2 años)
• **Sistema inmune débil** (VIH, cáncer, trasplantes)
• **Contacto reciente** con personas enfermas
• **Hospitalización reciente**

**Menciona todo lo que aplique:**"""
            
            self.agregar_mensaje_chat("Asistente IA", respuesta, "#00d4ff")
            
        elif paso == 3:
            # Evaluación final con IA
            self.estado_conversacion['datos_usuario']['factores_riesgo'] = mensaje
            self.mostrar_evaluacion_sintomas_avanzada()

    def mostrar_evaluacion_sintomas_avanzada(self):
        """Muestra la evaluación final de síntomas con análisis inteligente"""
        datos = self.estado_conversacion['datos_usuario']
        sintomas = datos['sintomas'].lower()
        
        # Análisis inteligente de síntomas usando transformers si está disponible
        señales_alerta = 0
        recomendacion = ""
        
        # Detectar señales de alerta con análisis más sofisticado
        if any(s in sintomas for s in ['dificultad', 'respirar', 'ahogo', 'falta aire', 'disnea', 'no puedo respirar']):
            señales_alerta += 3
            recomendacion = "🚨 **ATENCIÓN URGENTE REQUERIDA**\n\nLa dificultad respiratoria es una señal de alerta máxima que requiere evaluación médica INMEDIATA.\n"
        
        if any(s in sintomas for s in ['dolor pecho', 'opresión', 'presión pecho', 'dolor en el pecho']):
            señales_alerta += 2
        
        if any(s in sintomas for s in ['fiebre alta', '39', '40', '41', 'calentura fuerte']):
            señales_alerta += 1
        
        if any(s in sintomas for s in ['confusión', 'mareo', 'desorientado', 'perdida conocimiento']):
            señales_alerta += 3
        
        if any(s in sintomas for s in ['labios azules', 'azulado', 'morado', 'cianosis']):
            señales_alerta += 3
        
        # Generar evaluación basada en señales
        if señales_alerta >= 3:
            evaluacion = "🚨 **EVALUACIÓN: ATENCIÓN URGENTE REQUERIDA**\n\n"
            evaluacion += "Tus síntomas presentan MÚLTIPLES señales de alerta que requieren evaluación médica INMEDIATA.\n"
            evaluacion += "**No esperes - busca atención médica ahora mismo.**\n"
        elif señales_alerta >= 2:
            evaluacion = "⚠️ **EVALUACIÓN: CONSULTA MÉDICA URGENTE**\n\n"
            evaluacion += "Tus síntomas requieren evaluación médica profesional dentro de las próximas horas.\n"
        elif señales_alerta == 1:
            evaluacion = "📋 **EVALUACIÓN: CONSULTA MÉDICA RECOMENDADA**\n\n"
            evaluacion += "Te recomiendo consultar con un médico pronto para evaluación profesional.\n"
        else:
            evaluacion = "👁️ **EVALUACIÓN: MONITOREAR SÍNTOMAS**\n\n"
            evaluacion += "Observa la evolución de tus síntomas. Si empeoran, busca atención médica.\n"
        
        evaluacion += f"\n**Análisis detallado:**"
        evaluacion += f"\n• **Síntomas reportados:** {datos['sintomas']}"
        evaluacion += f"\n• **Duración:** {datos.get('tiempo', 'No especificado')}"
        evaluacion += f"\n• **Factores de riesgo:** {datos.get('factores_riesgo', 'No especificados')}"
        evaluacion += f"\n• **Nivel de alerta:** {señales_alerta}/5"
        
        evaluacion += """

**RECOMENDACIONES ESPECÍFICAS:**
• Busca atención médica según el nivel de alerta indicado
• Descansa e hidrátate bien
• Monitorea tu temperatura y respiración
• Aíslete si tienes fiebre para evitar contagios
• No te automediques

¿Quieres que te explique más sobre algún síntoma específico?"""
        
        self.agregar_mensaje_chat("Asistente IA", evaluacion, "#00d4ff")
        self.estado_conversacion['flujo_actual'] = 'menu_principal'

    def guia_analisis_imagen(self):
        """Guía para analizar imágenes"""
        self.estado_conversacion['flujo_actual'] = 'analisis'
        
        if not self.modelo_cargado_auto:
            mensaje = """
**ANÁLISIS INTELIGENTE DE IMÁGENES** 🔍

⚠️ **El modelo de IA no está cargado**
Para usar esta función necesitas:
1. Tener el archivo 'modelo_neumonia.h5' en la misma carpeta
2. O cargarlo manualmente

**Mientras tanto, puedo ayudarte con:**
• Evaluación de síntomas con Transformers
• Información médica precisa
• Guía de prevención y tratamiento

¿Qué información específica necesitas?"""
        else:
            mensaje = """
**ANÁLISIS INTELIGENTE DE IMÁGENES** 🔍

✅ **Modelo de IA cargado y listo**

**Para analizar una radiografía:**

1.  Ve al panel izquierdo "Analizador de Radiografías"
2.  Haz clic en **'Cargar Radiografía'**
3.  Selecciona tu imagen (JPG, PNG, JPEG)
4.  Presiona **'ANALIZAR IMAGEN'**
5.  Espera el resultado (2-3 segundos)

**¿Qué detecta el sistema de IA?**
• Opacidades pulmonares anormales
• Infiltrados compatibles con neumonía
• Consolidaciones pulmonares
• Patrones de infección específicos

** RECUERDA IMPORTANTE:** 
Este sistema es una herramienta de APOYO al diagnóstico. 
Siempre consulta con un médico especialista para un diagnóstico definitivo.

¿Tienes alguna pregunta sobre el proceso o los resultados?"""
        
        self.agregar_mensaje_chat("Asistente IA", mensaje, "#00d4ff")

    def procesar_flujo_analisis(self, mensaje):
        """Procesa preguntas sobre análisis"""
        if any(p in mensaje for p in ['ayuda', 'cómo', 'help', 'proceso']):
            self.guia_analisis_imagen()
        else:
            self.mostrar_menu_principal()

    def mostrar_info_general(self):
        """Muestra información general sobre neumonía"""
        mensaje = """
**INFORMACIÓN COMPLETA SOBRE NEUMONÍA** 

**¿Qué es la neumonía?**
Inflamación de los pulmones causada principalmente por infecciones que afectan los alvéolos pulmonares.

**Tipos principales:**
• **Neumonía adquirida en la comunidad** - La más común
• **Neumonía hospitalaria** - Adquirida en entornos hospitalarios
• **Neumonía por aspiración** - Por inhalación de líquidos/comida
• **Neumonía atípica** - Causada por microorganismos menos comunes

**¿Tienes alguna pregunta específica? Puedo responderla usando Transformers.**"""
        
        self.agregar_mensaje_chat("Asistente IA", mensaje, "#00d4ff")
        self.estado_conversacion['flujo_actual'] = 'menu_principal'

    def mostrar_info_emergencia(self):
        """Muestra información de emergencia"""
        mensaje = """
**SEÑALES DE EMERGENCIA - ATENCIÓN INMEDIATA** 

**Busca atención URGENTE si presentas:**

🆘 **Dificultad respiratoria severa:**
   - No puedes hablar por falta de aire
   - Respiras muy rápido (>30 respiraciones/minuto)
   - Sientes que te ahogas

🆘 **Signos de oxigenación baja:**
   - Labios, uñas o piel azulada/morada
   - Confusión, desorientación o somnolencia
   - Mareo al ponerte de pie

🆘 **Síntomas graves:**
   - Dolor torácico intenso y constante
   - Fiebre mayor a 40°C que no baja
   - Tos con sangre o flema con sangre
   - Presión arterial muy baja

**¿Qué hacer en emergencia?**
1. 🚑 **LLAMA A EMERGENCIA** inmediatamente
2. 📞 **Números importantes:**
   • Colombia: 123
3. 🏥 **Ve al hospital más cercano**
4. 💊 **Lleva tus medicamentos** y documentos médicos

**NO esperes si tienes estos síntomas. La neumonía puede ser mortal si no se trata a tiempo.**"""
        
        self.agregar_mensaje_chat("Asistente IA", mensaje, "#ff6b6b")
        self.estado_conversacion['flujo_actual'] = 'menu_principal'

    def procesar_mensaje_libre(self, mensaje):
        """Procesa mensajes libres no dirigidos"""
        mensaje_lower = mensaje.lower()
        
        if any(p in mensaje_lower for p in ['hola', 'buenas', 'hi', 'hello', 'saludos']):
            self.agregar_mensaje_chat("Asistente", "¡Hola! 😊 ¿En qué puedo ayudarte hoy? Puedes usar el menú o preguntarme libremente sobre neumonía y salud respiratoria.", "#00d4ff")
        
        elif any(p in mensaje_lower for p in ['gracias', 'thanks', 'agradezco']):
            self.agregar_mensaje_chat("Asistente", "¡De nada! 😊 Me alegra poder ayudarte. ¿Necesitas más información sobre algún tema específico?", "#00d4ff")
        
        elif any(p in mensaje_lower for p in ['adiós', 'bye', 'chao', 'nos vemos']):
            self.agregar_mensaje_chat("Asistente", "¡Hasta luego! 👋 Cuídate mucho y recuerda consultar con un médico para cualquier síntoma preocupante.", "#00d4ff")
        
        else:
            # Si no entendió incluso con transformers, ofrecer ayuda específica
            self.agregar_mensaje_chat("Asistente IA", 
                "No logro encontrar una respuesta específica para tu pregunta. ¿Podrías reformularla o ser más específico?\n\n" +
                "**Puedo ayudarte con:**\n" +
                "• Síntomas y diagnóstico\n• Tratamientos y medicamentos\n• Tiempos de recuperación\n• Prevención y vacunas\n• Información general sobre neumonía\n\n" +
                "También puedes usar el **menú principal** escribiendo **'5'**", 
                "#00d4ff")

    def cargar_modelo_automatico(self):
        """Carga automática del modelo"""
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
            ruta_modelo = os.path.join(script_dir, "modelo_neumonia.h5")
            
            if not os.path.exists(ruta_modelo):
                ruta_modelo = "modelo_neumonia.h5"
            
            if os.path.exists(ruta_modelo):
                self.modelo = load_model(ruta_modelo)
                self.modelo_cargado_auto = True
                print("✅ Modelo de neumonía cargado exitosamente")
            else:
                print("⚠ Modelo no encontrado en la ruta:", ruta_modelo)
        except Exception as e:
            print(f"✗ Error al cargar modelo: {e}")

    def cargar_imagen(self):
        """Carga una imagen para análisis"""
        try:
            ruta = filedialog.askopenfilename(
                title="Seleccionar radiografía de tórax",
                filetypes=[
                    ("Imágenes médicas", "*.jpg *.jpeg *.png *.bmp"),
                    ("Todos los archivos", "*.*")
                ]
            )
            
            if ruta:
                img = Image.open(ruta)
                img_display = img.resize((350, 350), Image.Resampling.LANCZOS)
                img_tk = ImageTk.PhotoImage(img_display)
                
                self.lbl_imagen.config(image=img_tk, text="")
                self.lbl_imagen.image = img_tk
                self.imagen_actual = ruta
                self.btn_analizar.config(state=tk.NORMAL)
                self.lbl_resultado.config(text="Imagen cargada ✓", fg="#51cf66")
                self.lbl_confianza.config(text="Presiona ANALIZAR para procesar")
                
                # Notificar en el chat
                self.agregar_mensaje_chat("Sistema", f"📸 Radiografía cargada exitosamente: {os.path.basename(ruta)}", "#51cf66")
                
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{e}")
            self.agregar_mensaje_chat("Sistema", f"❌ Error al cargar la imagen: {e}", "#ef4444")

    def analizar_imagen(self):
        """Analiza la imagen con el modelo de IA"""
        if not self.modelo or not self.imagen_actual:
            messagebox.showwarning("Advertencia", "No hay modelo cargado o imagen seleccionada")
            return
        
        try:
            # Mostrar estado de análisis
            self.lbl_resultado.config(text=" Analizando...", fg="#f59e0b")
            self.lbl_confianza.config(text="Procesando con IA...")
            self.btn_analizar.config(state=tk.DISABLED)
            self.root.update()
            
            # Preprocesar imagen
            img = image.load_img(self.imagen_actual, target_size=(150, 150))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Realizar predicción
            pred = self.modelo.predict(img_array, verbose=0)[0][0]
            
            # Interpretar resultados
            if pred > 0.5:
                resultado = "⚠️ POSIBLE NEUMONÍA DETECTADA"
                color = "#ef4444"
                confianza = pred * 100
                mensaje_chat = f"🔬 **Resultado del análisis:** Posible neumonía detectada ({confianza:.1f}% de confianza). **Consulta con un médico urgentemente.**"
                recomendacion = "Se recomienda evaluación médica inmediata y posible tratamiento antibiótico."
            else:
                resultado = "✅ RADIOGRAFÍA NORMAL"
                color = "#22c55e"
                confianza = (1 - pred) * 100
                mensaje_chat = f"🔬 **Resultado del análisis:** No se detectaron signos evidentes de neumonía ({confianza:.1f}% de confianza)."
                recomendacion = "Continúa con los cuidados preventivos y consulta a un médico si aparecen síntomas."
            
            # Actualizar interfaz
            self.lbl_resultado.config(text=resultado, fg=color)
            self.lbl_confianza.config(text=f"Confianza del modelo: {confianza:.1f}%")
            self.btn_analizar.config(state=tk.NORMAL)
            
            # Enviar resultado al chat
            self.agregar_mensaje_chat("Sistema de IA", mensaje_chat, color)
            self.agregar_mensaje_chat("Sistema de IA", f"**Recomendación:** {recomendacion}", color)
            
            # Agregar nota importante
            nota_importante = """
**📝 NOTA IMPORTANTE:**
Este resultado es generado por inteligencia artificial y debe ser interpretado por un médico especialista. 
El diagnóstico definitivo requiere evaluación clínica completa, exámenes físicos y posiblemente más pruebas."""
            
            self.agregar_mensaje_chat("Sistema", nota_importante, "#f59e0b")
            
        except Exception as e:
            error_msg = f"Error durante el análisis: {str(e)}"
            messagebox.showerror("Error", error_msg)
            self.lbl_resultado.config(text="Error en análisis", fg="#ef4444")
            self.lbl_confianza.config(text="")
            self.btn_analizar.config(state=tk.NORMAL)
            self.agregar_mensaje_chat("Sistema", f"❌ {error_msg}", "#ef4444")

def main():
    """Función principal"""
    try:
        root = tk.Tk()
        app = SistemaNeumoniaAvanzado(root)
        
        # Configuración adicional de la ventana
        root.resizable(True, True)
        root.minsize(1200, 700)
        
        print("🚀 Sistema de Detección de Neumonía iniciado correctamente")
        if TRANSFORMERS_AVAILABLE:
            print("🧠 Transformers cargados - IA Conversacional Activada")
            print("   - Modelo de sentimiento: nlptown/bert-base-multilingual-uncased-sentiment")
            print("   - Modelo QA: mrm8488/bert-small-finetuned-squadv2")
        else:
            print("⚠ Transformers no disponibles - Usando IA Básica")
        
        root.mainloop()
        
    except Exception as e:
        print(f"❌ Error al iniciar la aplicación: {e}")
        messagebox.showerror("Error Crítico", f"No se pudo iniciar la aplicación:\n{e}")

if __name__ == "__main__":
    main()