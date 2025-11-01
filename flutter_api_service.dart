import 'dart:convert';
import 'package:http/http.dart' as http;

/// Servicio para comunicarse con la API de Health Advisor
class ApiService {
  // URL base de tu API
  // En desarrollo local usa: http://10.0.2.2:8000 para Android emulator
  // o http://localhost:8000 para iOS simulator/web
  static const String baseUrl = 'http://localhost:8000';
  
  /// Verificar si la API está funcionando
  Future<bool> checkHealth() async {
    try {
      final response = await http.get(
        Uri.parse('$baseUrl/health'),
        headers: {'Content-Type': 'application/json'},
      ).timeout(const Duration(seconds: 5));
      
      if (response.statusCode == 200) {
        final data = json.decode(response.body);
        return data['status'] == 'healthy';
      }
      return false;
    } catch (e) {
      print('Error checking health: $e');
      return false;
    }
  }
  
  /// Analizar síntomas y obtener recomendaciones
  Future<HealthResponse> analyzeSymptoms({
    required String symptoms,
    int? age,
    String? medicalHistory,
  }) async {
    try {
      // Preparar los datos a enviar
      final body = {
        'symptoms': symptoms,
        if (age != null) 'age': age,
        if (medicalHistory != null && medicalHistory.isNotEmpty) 
          'medical_history': medicalHistory,
      };
      
      print('📤 Enviando solicitud a la API...');
      
      // Hacer la petición POST
      final response = await http.post(
        Uri.parse('$baseUrl/analyze'),
        headers: {'Content-Type': 'application/json'},
        body: json.encode(body),
      ).timeout(const Duration(seconds: 30));
      
      print('📥 Respuesta recibida: ${response.statusCode}');
      
      // Verificar si la respuesta es exitosa
      if (response.statusCode == 200) {
        final data = json.decode(response.body);
        return HealthResponse.fromJson(data);
      } else {
        // Error de la API
        final error = json.decode(response.body);
        throw Exception(error['detail'] ?? 'Error desconocido');
      }
    } catch (e) {
      print('❌ Error: $e');
      throw Exception('Error al conectar con el servidor: $e');
    }
  }
}

/// Modelo de datos para la respuesta de la API
class HealthResponse {
  final String recommendations;
  final String urgencyLevel;
  final String disclaimer;
  
  HealthResponse({
    required this.recommendations,
    required this.urgencyLevel,
    required this.disclaimer,
  });
  
  /// Crear objeto desde JSON
  factory HealthResponse.fromJson(Map<String, dynamic> json) {
    return HealthResponse(
      recommendations: json['recommendations'] ?? '',
      urgencyLevel: json['urgency_level'] ?? 'medio',
      disclaimer: json['disclaimer'] ?? '',
    );
  }
  
  /// Obtener color según urgencia
  String get urgencyColor {
    switch (urgencyLevel.toLowerCase()) {
      case 'alto':
        return '#EF4444'; // Rojo
      case 'medio':
        return '#F59E0B'; // Naranja
      case 'bajo':
        return '#10B981'; // Verde
      default:
        return '#6B7280'; // Gris
    }
  }
  
  /// Obtener emoji según urgencia
  String get urgencyEmoji {
    switch (urgencyLevel.toLowerCase()) {
      case 'alto':
        return '🚨';
      case 'medio':
        return '⚠️';
      case 'bajo':
        return '✅';
      default:
        return 'ℹ️';
    }
  }
}