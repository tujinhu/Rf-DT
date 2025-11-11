
import os, sys, re
import time
import threading
import subprocess
import numpy as np
import psutil



class REG:
    bat_path = os.path.join(sys.path[0], "config", "SITLRun.sh")
    barrier = None
    softtool_wait_time = 30

    
class RflySW:
    def __init__(self,num):
        self.BVNum(num)
        REG.barrier = threading.Barrier(num)
    
    def BVNum(self, num):
        newdata = ''
        with open(REG.bat_path, mode='r') as fline:
            for line in fline:
                if  line.find('VehicleNum=')!= -1:
                    line = line.replace(line,'VehicleNum={} \n'.format(num))
                newdata += line

        with open(REG.bat_path,mode='w',encoding='UTF-8') as f:
            f.write(newdata)

    def Start(self):  
        path = REG.bat_path
        if not os.access(path, os.X_OK):
            os.chmod(path, 0o755) 
        self.child = subprocess.Popen(['bash', path], stdout=subprocess.PIPE)
        print(f'Starting simulation software')
        time.sleep(REG.softtool_wait_time)

    def End(self):
        print(f'Exit simulation software')
        
        os.system('pgrep -f "px4" && pkill -f "px4"')
        os.system('pgrep -f "CopterSimUI" && pkill -f "CopterSimUI"')
        os.system('pgrep -f "QGroundControl" && pkill -f "QGroundControl"')
        os.system('pgrep -f "RflySim3D" && pkill -f "RflySim3D"')

        self.kill_process_and_children(self.child.pid)
        print('All closed')
        time.sleep(5)

    def kill_process_and_children(self, proc_pid):
        try:
            process = psutil.Process(proc_pid)
            for proc in process.children(recursive=True):
                proc.kill()
            process.kill()
        except psutil.NoSuchProcess:
            pass
    
