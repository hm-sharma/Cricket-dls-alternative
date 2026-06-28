import http.server
import socketserver
import json
import urllib.parse
from pathlib import Path
from dls_replacement import ImprovedDLSReplacement

PORT = 8000
calculator = ImprovedDLSReplacement(match_type='t20s')

class MyHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        # Serve from 'web' directory
        root = Path("web").absolute()
        parsed = urllib.parse.urlparse(path)
        rel_path = parsed.path.lstrip("/")
        if not rel_path:
            rel_path = "index.html"
        return str(root / rel_path)

    def do_POST(self):
        if self.path == "/api/calculate":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            try:
                data = json.loads(post_data.decode('utf-8'))
                action = data.get("action", "target")
                venue_avg = float(data.get("venue_avg", 160))
                
                # Innings 1 parameters
                team1_runs = int(data.get("team1_runs", 150))
                team1_wickets = int(data.get("team1_wickets", 5))
                team1_overs_faced = float(data.get("team1_overs_faced", 20.0))
                team1_overs_scheduled = float(data.get("team1_overs_scheduled", 20.0))
                
                # Innings 2 parameters
                team2_overs_scheduled = float(data.get("team2_overs_scheduled", 20.0))
                
                response_data = {}
                
                if action == "target":
                    target, t1_res, t2_res = calculator.calculate_revised_target(
                        team1_runs=team1_runs,
                        team1_overs_faced=team1_overs_faced,
                        team1_overs_scheduled=team1_overs_scheduled,
                        team1_wickets=team1_wickets,
                        team2_overs_scheduled=team2_overs_scheduled,
                        venue_avg=venue_avg
                    )
                    
                    # Proportional target for comparison
                    prop_target = int(team1_runs * (team2_overs_scheduled / team1_overs_faced)) + 1
                    
                    response_data = {
                        "status": "success",
                        "action": "target",
                        "revised_target": target,
                        "team1_resource": t1_res,
                        "team2_resource": t2_res,
                        "proportional_target": prop_target
                    }
                elif action == "par":
                    team2_overs_faced = float(data.get("team2_overs_faced", 0.0))
                    team2_wickets = int(data.get("team2_wickets", 0))
                    
                    par, t1_res, t2_res_used = calculator.calculate_par_score(
                        team1_runs=team1_runs,
                        team1_overs_faced=team1_overs_faced,
                        team1_overs_scheduled=team1_overs_scheduled,
                        team1_wickets=team1_wickets,
                        team2_overs_scheduled=team2_overs_scheduled,
                        team2_overs_faced=team2_overs_faced,
                        team2_wickets=team2_wickets,
                        venue_avg=venue_avg
                    )
                    
                    response_data = {
                        "status": "success",
                        "action": "par",
                        "par_score": par,
                        "team1_resource": t1_res,
                        "team2_resource_used": t2_res_used
                    }
                elif action == "curves":
                    # Generate resource percentage curves for charting
                    curve_data = {}
                    overs_range = [i for i in range(21)] # 0 to 20 overs
                    for w in [0, 2, 5, 8]:
                        curve_data[f"wickets_{w}"] = []
                        for over in overs_range:
                            balls_rem = int((20 - over) * 6)
                            res = calculator.get_resource_percentage(w, balls_rem, venue_avg)
                            curve_data[f"wickets_{w}"].append(res)
                    
                    response_data = {
                        "status": "success",
                        "action": "curves",
                        "overs": overs_range,
                        "curves": curve_data
                    }
                else:
                    response_data = {"status": "error", "message": "Invalid action"}
                    
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(response_data).encode('utf-8'))
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode('utf-8'))

        else:
            # Fallback to serving static files
            super().do_GET()

    def do_GET(self):
        # Delegate GET request to translate_path mapping and serve file
        super().do_GET()

# Allow address reuse to make restarting the server easy
socketserver.TCPServer.allow_reuse_address = True

with socketserver.TCPServer(("", PORT), MyHandler) as httpd:
    print(f"Server running at http://localhost:{PORT}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
