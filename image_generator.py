import numpy as np
import cv2
import random
import math
import os
from typing import Tuple, List, Dict
import json
import matplotlib.pyplot as plt
import string


"""
Interfaz principal para renderizar una imagen
Solo contiene dos metodos:  
    
    - get_mask: Devuelve una matriz indicando el valor alpha de cada uno de los pixeles.
                Esta mascara es la que le dara la silueta a las formas.
    - render: Devuelve una matriz BGR que representa a la forma (openCV representa colores en BGR en vez de RGB)

"""
class ShapeRendered:
    """
        Constructor base para todas las formas renderizadas
        
        Args:
            center: Tupla (x, y) con la posición central de la forma
            size: Tamaño de la forma en píxeles
    """
    def __init__(self, center: Tuple[int, int], size: int):
        self.center = center
        self.size = size
   
    def get_mask(self):
        """Devuelve una máscara vacía (será sobrescrita por las subclases)"""
        return np.zeros((self.size,self.size), np.uint8)

    def render(self):
        """Devuelve un render vacío en negro (será sobrescrito por las subclases)"""
        shape_render = np.zeros((self.size,self.size,3), np.uint8)
        return shape_render

# Renderiza una forma de Circulo
class CircleRender(ShapeRendered):
    def __init__(self, center: Tuple[int, int], diameter: int):
        """
        Constructor para círculos
        
        Args:
            center: Centro del círculo
            diameter: Diámetro del círculo
        """
        super().__init__(center, diameter)
        self.diameter = diameter
        self.radius = diameter//2

    def get_mask(self):
        mask = np.zeros((self.diameter, self.diameter), dtype=np.uint8)
        # Dibuja un círculo lleno en blanco (255) en el centro de la máscara
        cv2.circle(mask, (self.size//2, self.size//2), self.radius, 255, -1)
        return mask
    
# Renderiza una forma de Estrella
class StarRender(ShapeRendered):
    def __init__(self, center: Tuple[int, int], size: int):
        """
        Constructor para estrellas de 5 puntas
        
        Args:
            center: Centro de la estrella
            size: Tamaño de la estrella
        """
        super().__init__(center, size)

    def get_mask(self):
        """Crea una máscara con forma de estrella de 5 puntas"""
        
        mask = np.zeros((self.size, self.size), dtype=np.uint8)
        
        # Calculamos los radios exterior e interior de la estrella
        outer_radius = self.size // 2
        inner_radius = outer_radius // 2.5
        center_point = (self.size // 2, self.size // 2)
        
        # Generamos 10 puntos alternando entre exterior e interior
        points = []
        for i in range(10):
            angle = i * math.pi / 5
            if i % 2 == 0:  # Puntos Exteriores
                px = int(center_point[0] + outer_radius * math.cos(angle - math.pi/2))
                py = int(center_point[1] + outer_radius * math.sin(angle - math.pi/2))
            else:  # Puntos Interiores
                px = int(center_point[0] + inner_radius * math.cos(angle - math.pi/2))
                py = int(center_point[1] + inner_radius * math.sin(angle - math.pi/2))
            points.append([px, py])
        
        # Rellenamos el polígono de la estrella
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
        
        return mask

# Renderiza una forma de Cuadrado
class SquareRender(ShapeRendered):
    def __init__(self, center: Tuple[int, int], size: int):
        """
        Constructor para cuadrados
        
        Args:
            center: Centro del cuadrado
            size: Lado del cuadrado
        """
        super().__init__(center, size)

    def get_mask(self):
        """Genera una máscara cuadrada completamente llena"""
        mask = np.zeros((self.size, self.size), dtype=np.uint8)
        mask[:, :] = 255
        return mask

# Renderiza una forma de Corazon  
class HeartRender(ShapeRendered):
    def __init__(self, center: Tuple[int, int], size: int):
        """
        Constructor para corazones
        
        Args:
            center: Centro del corazón
            size: Tamaño del corazón
        """
        super().__init__(center, size)
        
    def get_mask(self):
        """
        Genera una máscara con forma de corazón usando la ecuación matemática
        del corazón en coordenadas cartesianas
        """
        # Creamos una grilla de coordenadas normalizada
        xlin = np.linspace(-1, 1, self.size)
        ylin = np.linspace(1.75, -1.25, self.size)
        xv, yv = np.meshgrid(xlin, ylin)

        # Aplicamos la ecuación del corazón
        xv1 = (xv**(2))**(1/3) - np.sqrt(1-xv**2)
        xv2 = (xv**(2))**(1/3) + np.sqrt(1-xv**2)

        # Determinamos qué píxeles están dentro de la forma
        mask = (xv1 < yv) & (xv2 > yv) 
        mask = mask * 255
        return mask

# Interfaz principal para los decorators en el pipeline de renderizado
# Son los que iran modificando el render de la forma antes de pegarla en la imagen final
class RenderDecorator(ShapeRendered):
    def __init__(self):
        self.decoratee = None

    def get_mask(self):
        return self.decoratee.get_mask()

    def render(self):
        return self.decoratee.render()
    
    def decorate(self, shape: ShapeRendered):
        self.decoratee = shape 
        return self

"""
Decorator que dado un color base, colorea el render con un color elegido 
aleatoriamente en un rango empezando desde el color base 
"""
class RandomColorer(RenderDecorator):
    def __init__(self, base_hue : int, hue_range :int , sat_range: Tuple[int,int], val_range: Tuple[int,int]):
        
        """
        Constructor del coloreador aleatorio
        
        Args:
            base_hue: Tono base en HSV (0-180)
            hue_range: Rango de variación del tono
            sat_range: Rango de saturación (min, max)
            val_range: Rango de valor/brillo (min, max)
        """
        # Seleccionamos un tono aleatorio dentro del rango
        self.hue = (base_hue + random.randint(0,hue_range)) % 180
        self.sat = random.randint(sat_range[0], sat_range[1])
        self.val = random.randint(val_range[0], val_range[1])

    def render(self):
        """Aplica el color aleatorio a la forma base"""

        # Obtenemos el render base
        base_render = self.decoratee.render()
        # Seteamos los canales HSV con los valores aleatorios
        base_render[:,:,0] = self.hue
        base_render[:,:,1] = self.sat
        base_render[:,:,2] = self.val
        
        colored_render = cv2.cvtColor(base_render[:,:,:3], cv2.COLOR_HSV2BGR)
        
        return colored_render

# Clase base para los texturadores, los que aplicaran una textura en algun paso del renderizado
# A Textura le llamaremos a un patron que modificara el canal de value en la representacion HSV de la forma.
class Texturer(RenderDecorator):
    def __ini__(self):
        pass
    
    def get_texture(self, size):
        """
        Método base que devuelve una textura vacía.
        Las subclases lo sobrescriben para generar texturas específicas.
        
        Args:
            size: Dimensiones de la textura (altura, ancho)
            
        Returns:
            Matriz de textura (valores que se sumarán al canal V de HSV)
        """
        return np.zeros(size[:2]) 

    def apply_texture(self, render):
        """
        Aplica la textura al render modificando el canal de valor en HSV
        
        Args:
            render: Imagen en formato BGR
            
        Returns:
            Imagen con textura aplicada
        """
        # Generamos la textura del tamaño correcto
        texture = self.get_texture(render.shape[0:2])

        # Convertimos la imagen de BGR a HSV (openCV guarda las imagenes en BGR en vez de RGB)
        hsv_image = cv2.cvtColor(render, cv2.COLOR_BGR2HSV)
        hsv_image = hsv_image.astype(np.float64)
        
        # Aplicamos la textura al canal V y saturamos los valores en 0 y 255
        hsv_image[:,:,2] = np.clip(hsv_image[:,:,2] + texture, 0, 255)
        hsv_image = hsv_image.astype(np.uint8)
        
        # Reconvertimos la imagen de HSV a BGR
        textured_render = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

        return textured_render
        
    def render(self):
        """Renderiza aplicando la textura sobre el render base"""
        base_render = self.decoratee.render()
        return self.apply_texture(base_render)

# Texturer que aplica una textura Rocosa
class RockyTexturer(Texturer):

    def get_texture(self, size):
        """
        Genera una textura rocosa usando ruido aleatorio suavizado
        
        Args:
            size: Dimensiones de la textura
            
        Returns:
            Textura con aspecto rocoso
        """
        rocky = np.random.rand(size[0],size[1]) * 255 - 125
        rocky = cv2.GaussianBlur(rocky, (5, 5), 0.5)
        
        return rocky
    
# Texturer que no aplica ninguna textura
class SmoothTexturer(Texturer):
    """Devuelve una textura vacía (superficie lisa)"""
    def get_texture(self, size):
        return np.zeros(size)

# Texturer que aplica una textura ondulada
class WavyTexturer(Texturer):
    def get_texture(self, size):
        """
        Genera una textura ondulada usando una función seno
        
        Args:
            size: Dimensiones de la textura
            
        Returns:
            Textura con patrón de ondas
        """
        wavy = np.zeros(size, dtype=np.float32)
        # Aplicamos una onda sinusoidal en la dirección vertical
        for y in range(size[0]):
            wave_value = 75 * math.sin(y * 0.75)  # Onda seno con amplitud 75
            wavy[y, :] = wave_value

        return wavy    

# Texturer que aplica una textura Punteada
class DottedTexturer(Texturer):
    """
        Genera una textura con puntos distribuidos uniformemente
        
        Args:
            size: Dimensiones de la textura
            
        Returns:
            Textura punteada
    """
    # Empezamos con un valor base levemente elevado
    def get_texture(self, size):
        dotted = np.ones(size, dtype=np.float32) * 0.8
        # Agregamos puntos más oscuros cada 10 píxeles
        for i in range(0, size[0], 10):
            for j in range(0, size[1], 10):
                if i < size[0] - 5 and j < size[1] - 5:
                    dotted[i:i+5, j:j+5] = - 100 
        
        return dotted
        

# Wrapper principal que contiene el pipeline de renderizado
class RandomShape:
    def __init__(self, tag: string, center: Tuple[int, int], size: int, rendered_constructor):
        """
        Wrapper que encapsula una forma con su pipeline de renderizado
        
        Args:
            tag: Etiqueta identificando el tipo de forma ('circle', 'square', etc.)
            center: Posición central de la forma
            size: Tamaño de la forma
            rendered_constructor: Constructor de la clase de renderizado
        """
        self.tag = tag
        self.rendered = rendered_constructor(center, size)
        self.center = center
        self.size = size
    
    def get_bounding_box(self):
        """
        Calcula el bounding box (caja delimitadora) de la forma
        
        Returns:
            Tupla (x_left, y_top, x_right, y_bottom)
        """
        x, y = self.center
        xl = x - self.size//2
        yt = y - self.size//2
        return (xl, yt, xl + self.size, yt + self.size)
    
    def check_overlap(self, other_shape, margin: int = 30) -> bool:
        """
        Verifica si esta forma se solapa con otra
        
        Args:
            other_shape: Otra forma a verificar
            margin: Margen adicional a considerar
            
        Returns:
            True si hay solapamiento, False si no
        """
        x1l, y1t, x1r, y1b = self.get_bounding_box()
        x2l, y2t, x2r, y2b = other_shape.get_bounding_box()
        # Verificamos si los bounding boxes se intersectan
        return not (x1l - margin >= x2r or x2l - margin >= x1r or
                    y1t - margin >= y2b or y2t - margin >= y1b)

    def add_render_step(self, render_decorator):
        self.rendered = render_decorator.decorate(self.rendered)
    
    def draw_shape(self):
        """Ejecuta el pipeline completo de renderizado y devuelve la imagen"""
        return self.rendered.render()
    
    def get_transparency_mask(self):
        """Obtiene la máscara de transparencia de la forma"""
        return self.rendered.get_mask()


class ShapeImageGenerator:
    def __init__(self, image_width=800, image_height=600, margin=10):
        """
        Generador de imágenes con formas aleatorias
        
        Args:
            image_width: Ancho de las imágenes generadas
            image_height: Alto de las imágenes generadas
            margin: Margen mínimo entre formas
        """
        self.image_width = image_width
        self.image_height = image_height
        self.margin = margin
        
        self.existing_shapes = []

        # Definimos las propiedades de cada tipo de forma
        self.shape_config = {
            'circle': {
                'rendered' : CircleRender,
                'color_hue': 120,  # Azul en HSV
                'texture_type': RockyTexturer,
                'min_size': 40,
                'max_size': 60
            },
            'square': {
                'rendered' : SquareRender,
                'color_hue': 60,   # Verde en HSV
                'texture_type': SmoothTexturer,
                'min_size': 40,
                'max_size': 120
            },
            'star': {
                'rendered' : StarRender,
                'color_hue': 25,   # Amarillo en HSV
                'texture_type': WavyTexturer,
                'min_size': 40,
                'max_size': 100
            },
            'heart': {
                'rendered' : HeartRender,
                'color_hue': 0,    # Rojo en HSV
                'texture_type': DottedTexturer,
                'min_size': 40,
                'max_size': 100
            }
        }
        
    def _apply_salt_and_pepper_noise(self, image: np.ndarray, noise_ratio: float = 0.01) -> np.ndarray:
        """
        Aplica ruido de sal y pimienta a la imagen
        
        Args:
            image: Imagen a la que aplicar el ruido
            noise_ratio: Proporción de píxeles a corromper
            
        Returns:
            Imagen con ruido aplicado
        """
        noisy_image = image.copy()
        h, w, c = noisy_image.shape
        
        # Calculamos cuántos píxeles vamos a corromper
        num_pixels = int(noise_ratio * h * w)
        
        # Agregamos sal (ruido blanco)
        for _ in range(num_pixels // 2):
            x = random.randint(0, w - 1)
            y = random.randint(0, h - 1)
            noisy_image[y, x] = [255, 255, 255]
        
        # Agregamos sal (ruido blanco)
        for _ in range(num_pixels // 2):
            x = random.randint(0, w - 1)
            y = random.randint(0, h - 1)
            noisy_image[y, x] = [0, 0, 0]
        
        return noisy_image
    
    def _apply_gaussian_noise(self, image: np.ndarray, mean: float = 0, std: float = 25) -> np.ndarray:
        """
        Aplica ruido gaussiano a la imagen
        
        Args:
            image: Imagen a la que aplicar el ruido
            mean: Media de la distribución gaussiana
            std: Desviación estándar del ruido
            
        Returns:
            Imagen con ruido gaussiano
        """
        # Generamos ruido con distribución normal
        noise = np.random.normal(mean, std, image.shape).astype(np.float32)
        noisy_image = image.astype(np.float32) + noise
        
        # Saturamos los valores al rango válido [0, 255]
        noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
        
        return noisy_image
    
    def _apply_fog_effect(self, image: np.ndarray, intensity: float = 0.3) -> np.ndarray:
        """
        Aplica un efecto de niebla a la imagen
        
        Args:
            image: Imagen a procesar
            intensity: Intensidad de la niebla (0-1)
            
        Returns:
            Imagen con efecto de niebla
        """
        
        h, w = image.shape[:2]
        
        # Creamos una máscara de niebla
        fog_mask = np.zeros((h, w), dtype=np.float32)
        
        # Generamos múltiples capas de ruido a diferentes escalas
        for scale in [20, 40, 80]:
            for y in range(h):
                for x in range(w):
                    # Función de ruido simple usando ondas seno
                    noise_val = (
                        math.sin(x / scale) * math.sin(y / scale) +
                        math.sin(x / (scale * 0.7)) * math.cos(y / (scale * 0.7)) * 0.5
                    )
                    fog_mask[y, x] += noise_val * 0.3
        
        # Normalizamos y aplicamos la intensidad
        fog_mask = (fog_mask + 1) * 0.5  # Normalizamos a [0, 1]
        fog_mask = np.clip(fog_mask * intensity, 0, 1)
        
        # Aplicamos la niebla (mezclamos con blanco/gris claro)
        foggy_image = image.astype(np.float32)
        fog_color = np.array([200, 200, 200], dtype=np.float32)  # Color gris claro para la niebla
        
        for c in range(3):
            foggy_image[:, :, c] = (
                foggy_image[:, :, c] * (1 - fog_mask) + 
                fog_color[c] * fog_mask
            )
        
        return np.clip(foggy_image, 0, 255).astype(np.uint8)
    
    def _apply_random_effect(self, image: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Aplica aleatoriamente uno de los efectos de ruido disponibles
        
        Args:
            image: Imagen a procesar
            
        Returns:
            Tupla (imagen procesada, nombre del efecto aplicado)
        """

        effects = ['salt_pepper', 'gaussian', 'fog', 'none']
        chosen_effect = random.choice(effects)
        
        if chosen_effect == 'salt_pepper':
            noise_ratio = random.uniform(0.005, 0.02)  # 0.5% a 2% de píxeles
            processed_image = self._apply_salt_and_pepper_noise(image, noise_ratio)
        
        elif chosen_effect == 'gaussian':
            std = random.uniform(10, 30)  # Intensidad variable del ruido
            processed_image = self._apply_gaussian_noise(image, 0, std)
        
        elif chosen_effect == 'fog':
            intensity = random.uniform(0.2, 0.5)    #Intensidad variable de la niebla
            processed_image = self._apply_fog_effect(image, intensity)
        
        else:  # 'none'
            processed_image = image
        
        return processed_image, chosen_effect

    def check_shape_valid(self, shape: RandomShape):
        """
        Verifica si una forma se puede colocar en la imagen sin solaparse con otras
        
        Args:
            shape: Forma a validar
            
        Returns:
            True si la forma es válida (no se solapa y está dentro de límites)
        """
        xl, yt, xr, yb = shape.get_bounding_box()

        # Verificamos solapamiento con formas existentes
        not_valid = any(map(shape.check_overlap, self.existing_shapes)) 

        # Verificamos que esté dentro de los límites de la imagen
        not_valid = not_valid or (xr > self.image_width or yb > self.image_height)
        not_valid = not_valid or (xl < 0 or yt < 0)
        return not not_valid  

    def generate_image(self, num_shapes: int = None) -> Tuple[np.ndarray, Dict]:
        """
        Genera una imagen con formas aleatorias
        
        Args:
            num_shapes: Número de formas a generar (si es None, se elige aleatoriamente)
            
        Returns:
            Tupla (imagen generada, diccionario con información)
        """

        if num_shapes is None:
            num_shapes = random.randint(5, 25)
        
        # Creamos una imagen negra
        image = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8) * 255
        
        # Llevamos cuenta de cuántas formas de cada tipo generamos
        shape_counts = {'circle': 0, 'square': 0, 'star': 0, 'heart': 0}
        
        self.existing_shapes.clear()
        
        attempts = 0
        max_attempts = 10  # Prevenimos bucles infinitos
        
        # Creamos una grilla de posiciones para distribuir las formas
        xlin = np.linspace(50, self.image_width - 50, 5)
        ylin = np.linspace(50, self.image_height - 50, 5)

        xv, yv = np.meshgrid(xlin, ylin)
        grid = np.stack((xv, yv), axis=-1)

        offset = 10
        # Iteramos sobre cada posición de la grilla
        for row in grid:
            for x, y in row:
                attempts = 0
                # Intentamos colocar una forma en esta posición
                while attempts < max_attempts:
                    attempts += 1

                    # Elegimos una categoria aleatoria
                    shape_type = random.choice(list(self.shape_config.keys()))
                    config = self.shape_config[shape_type]
                    
                    # Generamos los valores aleatorios sobre size y coordenada
                    rendered = config['rendered']
                    size = random.randint(config['min_size'], config['max_size'])
                    center_x = int(x) + random.randint(-offset,offset)
                    center_y = int(y) + random.randint(-offset,offset)

                    # Inicializamos el pipeline
                    shape = RandomShape(shape_type, (center_x, center_y), size, rendered)

                    # Si la forma no es válida, lo intentamos de nuevo
                    if not (self.check_shape_valid(shape)): continue
                    
                    # Agregamos el coloreador con variación aleatoria
                    colorer = RandomColorer(config['color_hue'], 30, (150, 255), (125,255))
                    shape.add_render_step(colorer)

                    # Agregamos el texturizador correspondiente
                    texturer = config['texture_type']()
                    shape.add_render_step(texturer)
                    
                    # Dibujamos la forma en la imagen
                    self.draw_shape_to_image(image, shape)
                    
                    # Guardamos la forma y actualizamos el contador
                    self.existing_shapes.append(shape)
                    shape_counts[shape_type] += 1

                    break # Forma colocada exitosamente, pasamos a la siguiente posición
        
        # Aplicamos un efecto aleatorio después de generar todas las formas
        processed_image, effect_applied = self._apply_random_effect(image)
        
        # Agregamos la información del efecto al resultado
        result_info = {
            'shapes': shape_counts,
            'total_shapes': sum(shape_counts.values()),
            'effect_applied': effect_applied
        }
        
        return processed_image, result_info

    def draw_shape_to_image(self, image, shape):
        """
        Dibuja una forma en la imagen usando blending con transparencia
        
        Args:
            image: Imagen destino donde dibujar
            shape: Forma a dibujar
        """
        # Renderizamos la forma
        render_shape = shape.draw_shape()
        
        # Obtenemos la máscara de transparencia (normalizada a [0, 1])
        alpha_mask = shape.get_transparency_mask() / 255
        alpha_mask = np.expand_dims(alpha_mask, axis=2)
        
        # Obtenemos el bounding box para saber dónde colocar la forma
        xl, yt, xr, yb = shape.get_bounding_box()
        
        # Aplicamos blending: mezcla = imagen_vieja * (1 - alpha) + forma_nueva * alpha
        image[yt:yb, xl:xr] = (
                image[yt:yb, xl:xr] * (1 - alpha_mask) + 
                render_shape[:,:,:3] * alpha_mask
            ).astype(np.uint8)
    


    def generate_dataset(self, num_images: int, output_dir: str = "dataset"):
        """
        Genera un dataset completo de imágenes con anotaciones
        
        Args:
            num_images: Cantidad de imágenes a generar
            output_dir: Directorio donde guardar el dataset
        """
        # Creamos el directorio si no existe
        os.makedirs(output_dir, exist_ok=True)
        
        all_annotations = []
        effect_stats = {'salt_pepper': 0, 'gaussian': 0, 'fog': 0, 'none': 0}
        
        # Generamos cada imagen
        for i in range(num_images):
            
            # Generamos la imagen
            image, image_info = self.generate_image()
            
            # Guardamos la imagen
            filename = f"image_{i:04d}.png"
            cv2.imwrite(os.path.join(output_dir, filename), image)
            
            # Llevamos estadísticas de los efectos aplicados
            effect_stats[image_info['effect_applied']] += 1
            
            # Guardamos la anotación de esta imagen
            annotation = {
                'filename': filename,
                'shapes': image_info['shapes'],
                'total_shapes': image_info['total_shapes'],
                'effect_applied': image_info['effect_applied']
            }
            all_annotations.append(annotation)
            
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{num_images} images")
        
        # Guardamos el Json de anotaciones
        with open(os.path.join(output_dir, "annotations.json"), 'w') as f:
            json.dump(all_annotations, f, indent=2)
        
        print(f"Dataset generation complete! {num_images} images saved to {output_dir}")
        print(f"Annotations saved to {output_dir}/annotations.json")
        
        # Mostramos Estadisticas
        total_shapes = sum(ann['total_shapes'] for ann in all_annotations)
        shape_totals = {shape: sum(ann['shapes'][shape] for ann in all_annotations) 
                       for shape in ['circle', 'square', 'star', 'heart']}
        
        print("\nDataset Statistics:")
        print(f"Total shapes across all images: {total_shapes}")
        for shape, count in shape_totals.items():
            print(f"  {shape.capitalize()}s: {count}")
        
        print("\nEffect Statistics:")
        for effect, count in effect_stats.items():
            percentage = (count / num_images) * 100
            print(f"  {effect.replace('_', ' ').title()}: {count} ({percentage:.1f}%)")

if __name__ == "__main__":

    # Inicializamos nuestro generados de Imagenes
    generator = ShapeImageGenerator(image_width=400, image_height=300, margin=15)
    
    generator.generate_dataset(num_images=200, output_dir="shape_dataset")
    
    # Generamos una sola imagen de prueba
    test_image, test_info = generator.generate_image(num_shapes=15)
    print(f"Test image shape counts: {test_info['shapes']}")
    print(f"Effect applied: {test_info['effect_applied']}")
    
    # La guardamos
    cv2.imwrite("test_image.png", test_image)
    print("Test image saved as 'test_image.png'")