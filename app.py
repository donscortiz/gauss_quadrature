import os
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Fixed Nodes (t) and Weights (w) database for Gaussian Quadrature
GAUSS_DATA = {
    2: {
        'nodes': [-0.5773502692, 0.5773502692],
        'weights': [1.0, 1.0]
    },
    3: {
        'nodes': [-0.7745966692, 0.0, 0.7745966692],
        'weights': [0.5555555556, 0.8888888889, 0.5555555556]
    },
    4: {
        'nodes': [-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116],
        'weights': [0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451]
    },
    5: {
        'nodes': [-0.9061798459, -0.5384693101, 0.0, 0.5384693101, 0.9061798459],
        'weights': [0.2369268851, 0.4786286705, 0.5688888889, 0.4786286705, 0.2369268851]
    }
}

def evaluate_model(x, expression):
    safe_dict = {
        'np': np,
        'x': x,
        'Math': np,
        'sin': np.sin,
        'cos': np.cos,
        'tan': np.tan,
        'exp': np.exp,
        'log': np.log,
        'sqrt': np.sqrt,
        'pi': np.pi
    }
    clean_expr = expression.replace('Math.', 'np.')
    return eval(clean_expr, {"__builtins__": None}, safe_dict)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No input data provided.'})

        expression = data.get('expression', '').strip()
        
        try:
            a = float(data.get('a', '0'))
            b = float(data.get('b', '0'))
            n = int(data.get('n', '2'))
        except ValueError:
            return jsonify({'status': 'error', 'message': 'Invalid numerical formatting for parameters.'})

        if n not in [2, 3, 4, 5]:
            return jsonify({'status': 'error', 'message': 'Precision scale bounds fault: Select between 2 and 5 points.'})

        nodes = GAUSS_DATA[n]['nodes']
        weights = GAUSS_DATA[n]['weights']
        
        c1 = (b - a) / 2.0
        c2 = (b + a) / 2.0
        
        total_sum = 0
        steps = []
        
        for i in range(n):
            t = nodes[i]
            w = weights[i]
            
            transformed_x = c1 * t + c2
            
            try:
                f_val = float(evaluate_model(transformed_x, expression))
            except Exception as e:
                return jsonify({'status': 'error', 'message': f'Mathematical evaluation error in function: {str(e)}'})
                
            product = w * f_val
            total_sum += product
            
            steps.append({
                'point': i + 1,
                'node': t,
                'weight': w,
                'x': transformed_x,
                'fx': f_val,
                'product': product
            })
            
        final_integral = c1 * total_sum
        
        return jsonify({
            'status': 'success',
            'final_integral': final_integral,
            'steps': steps
        })

    except Exception as general_err:
        return jsonify({'status': 'error', 'message': f'Unexpected Execution Failure: {str(general_err)}'})

if __name__ == '__main__':
    app.run(debug=True)