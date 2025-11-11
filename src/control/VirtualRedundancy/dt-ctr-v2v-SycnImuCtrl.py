#!/usr/bin/env python3

import rospy
import os, sys
import threading
import time, re
import pandas as pd
import math
import torch
import subprocess
import numpy as np
from collections import deque
from utils.RflyREG import REG
from utils.RflyDB import RflyDB
import utils.RflyCtrl as RflyCtrl
import utils.RflySoftwarm as RflySW
import utils.PX4MavCtrlV4 as PX4MavCtrler
from torch.utils.data import DataLoader, Dataset, TensorDataset
from geometry_msgs.msg import TwistStamped, PoseStamped
from transforms3d.euler import quat2euler
from std_msgs.msg import Float32MultiArray
from transforms3d.euler import quat2euler
import torch
import torch.nn as nn
import queue
import matplotlib.pyplot as plt

class DummyUAVDataset(Dataset):
    def __init__(self, window_size=30, step_size=3, batch_size=8, node_num=30):
        self.window_size = window_size

        base_data_path = os.path.join(sys.path[0], '..', 'config', 'data_buff')
        columns = [ 'accelerometer_m_s2[0]', 'accelerometer_m_s2[1]', 'accelerometer_m_s2[2]']
        # columns = ['gyro_rad[0]', 'gyro_rad[1]', 'gyro_rad[2]', 'accelerometer_m_s2[0]', 'accelerometer_m_s2[1]', 'accelerometer_m_s2[2]', 'magnetometer_ga[0]', 'magnetometer_ga[1]', 'magnetometer_ga[2]']
        sim_data = pd.read_csv(base_data_path + '/all_sycn_sim_data_mode2_6.csv', usecols=columns).to_numpy()
        raw_data = pd.read_csv(base_data_path + '/all_sycn_raw_data_mode2_6.csv', usecols=columns).to_numpy()
        err_data = pd.read_csv(base_data_path + '/all_sycn_err_data_mode2_6.csv', usecols=columns).to_numpy()
        # print(f'sim_data:{sim_data.shape} raw_data:{raw_data.shape} err_data:{err_data.shape}')

        self.dataset_x  = self.data_to_model(data=sim_data, sequence_length=window_size, step_size=step_size, node_num=node_num)
        self.dataset_y  = self.data_to_model(data=raw_data, sequence_length=window_size, step_size=step_size, node_num=node_num)
        self.dataset_e = self.data_to_model(data=err_data, sequence_length=window_size, step_size=step_size, node_num=node_num)

        dataset = TensorDataset(self.dataset_x, self.dataset_e, self.dataset_y)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
        sh = next(iter(self.dataloader))[0].shape
        print(f'dataloader Len: {len(self.dataloader)} dataloader Shape: {sh}')
        self.node_num = sh[1]
        self.node_feature = sh[2]
        
    def data_to_model(self, data, sequence_length=120, step_size=25, node_num=30):
        data = torch.tensor(data, dtype=torch.float32)
        sequences = []
        N = data.shape[0]
        
        for start_idx in range(0, N - sequence_length + 1, step_size):
            sequence = data[start_idx:start_idx + sequence_length]
            sequences.append(sequence)
        
        sequences = torch.stack(sequences)
        _len, seq_len, F_in = sequences.size()
        sequences = sequences.view(_len, node_num, (seq_len * F_in)//node_num) 
        return sequences

class MavConfig:
    def generate_trajectory(shape, total_time=10, time_step=0.1, repetitions=1.0, **kwargs):
        total_duration = total_time * repetitions
        time_points = np.arange(0, total_duration, time_step)
        trajectory = []

        if shape == 'circle':
            radius = kwargs.get('radius', 1)
            center_x = kwargs.get('center_x', 0)
            center_y = kwargs.get('center_y', 0)
            center_z = kwargs.get('center_z', 0)
            for t in time_points:
                relative_t = t % total_time
                angle = 2 * np.pi * (t / total_time) 
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                z = center_z
                trajectory.append([x, y, z])

        elif shape == 'rectangle':
            width = kwargs.get('width', 2)
            height = kwargs.get('height', 2)
            center_x = kwargs.get('center_x', 0)
            center_y = kwargs.get('center_y', 0)
            center_z = kwargs.get('center_z', 0)
            perimeter = 2 * (width + height)
            speed = perimeter / total_time
            for t in time_points:
                total_distance = speed * t
                distance = total_distance % perimeter
                if distance < width:
                    x = center_x - width / 2 + distance
                    y = center_y - height / 2
                elif distance < width + height:
                    x = center_x + width / 2
                    y = center_y - height / 2 + (distance - width)
                elif distance < 2 * width + height:
                    x = center_x + width / 2 - (distance - width - height)
                    y = center_y + height / 2
                else:
                    x = center_x - width / 2
                    y = center_y + height / 2 - (distance - 2 * width - height)
                z = center_z
                trajectory.append([x, y, z])

        elif shape == 'figure8':
            radius = kwargs.get('radius', 1)
            center_x = kwargs.get('center_x', 0)
            center_y = kwargs.get('center_y', 0)
            center_z = kwargs.get('center_z', 0)
            for t in time_points:
                cycle_ratio = t / total_time  
                x = center_x + radius * np.sin(2 * np.pi * cycle_ratio)
                y = center_y + radius * np.sin(4 * np.pi * cycle_ratio)
                z = center_z
                trajectory.append([x, y, z])

        elif shape == 'sin':
            amplitude = kwargs.get('amplitude', 1)
            frequency = kwargs.get('frequency', 1)
            center_x = kwargs.get('center_x', 0)
            center_y = kwargs.get('center_y', 0)
            center_z = kwargs.get('center_z', 0)
            for t in time_points:
                cycle_ratio = t / total_time  
                x = center_x + t 
                y = center_y + amplitude * np.sin(2 * np.pi * frequency * cycle_ratio)
                z = center_z
                trajectory.append([x, y, z])

        return trajectory
    
    def plot_single_trajectory(trajectory, title, save_path):
        trajectory = np.array(trajectory)
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        z = trajectory[:, 2]

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(x, y, z, linewidth=2, label='Trajectory')
        ax.scatter(x[0], y[0], z[0], color='green', s=100, marker='o', label='Start')
        ax.scatter(x[-1], y[-1], z[-1], color='red', s=100, marker='x', label='End')

        ax.set_title(title)
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_zlabel('Z Position')
        ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close() 

class DP:
    seq_len = 150
    batch_size = 8
    input_channel = 3
    node_num = 15
    node_feature = (seq_len * input_channel) // node_num
    all_seq = seq_len * input_channel * batch_size

class EnhancedDT:
    def __init__(self, model='None'):
        self.model = model
        self.model.eval()
        self.hz = 100

        self.dataset = DummyUAVDataset(step_size=1, window_size=DP.seq_len, batch_size=DP.batch_size, node_num=DP.node_num)
        self.data_iter = None

        self.dt_imu_sub = rospy.Subscriber('dt_acc', Float32MultiArray, self.dt_imu_callback)
        self.enhanced_pub = rospy.Publisher('enhanced_imu', Float32MultiArray, queue_size=10)
        self.dt_imu_buffer = deque(maxlen=DP.all_seq) 
        self.recons_buffer = deque(maxlen=DP.all_seq)  
        self.lock = threading.Lock()  
        self.stop_event = threading.Event()
        self.max_delay = 0.1
        self.time_tolerance = 0.05  

        self.online_enhanced_thread = threading.Thread(target=self.online_enhanced)
        self.online_enhanced_thread.daemon = True     

    def online_enhanced(self):
        rate = rospy.Rate(self.hz)
        while True:
            predict_enhanced_virtual = self.predict_enhanced_virtual()
            self.recons_buffer.append((rospy.Time.now(), predict_enhanced_virtual))

            raw_imu, recons = self.find_nearest_pair()
            if raw_imu is not None and recons is not None:
                try:
                    enhanced_imu = Float32MultiArray()
                    enhanced_imu.data = predict_enhanced_virtual.flatten().tolist()
                    self.enhanced_pub.publish(enhanced_imu)
                    
                except Exception as e:
                    rospy.logerr(f"Error in enhancement: {str(e)}")
                    print(f"Error in enhancement: {str(e)}")
            
            rate.sleep()

    def get_model_input_data(self):
        if self.data_iter is None:
            self.data_iter = iter(self.dataset.dataloader)
        try:
            sim, id, rea = next(self.data_iter)
            return sim
        except StopIteration:
            self.data_iter = iter(self.dataset.dataloader)
            sim, id, rea = next(self.data_iter)
            return sim
    
    def predict_enhanced_virtual(self):
        with self.lock:
            if len(self.dt_imu_buffer) < DP.all_seq:
                return None
            x_v_seq = []
            for i in range(0, DP.seq_len*DP.batch_size):
                _, msg = self.dt_imu_buffer[i]
                x_v_seq.append(torch.tensor([msg.data[0],msg.data[1],msg.data[2]], dtype=torch.float32))
            input = torch.stack(x_v_seq)
            x_input = input.view(-1, DP.node_num, DP.node_feature)
            # x_input = self.get_model_input_data()
            
            with torch.no_grad():
                delta_pred, _, _ = self.model(x_input, mode='infer')
                enhanced = delta_pred[0].detach().cpu().numpy().reshape(-1, 3)
                return enhanced 

    def dt_imu_callback(self, msg):
        with self.lock:
            self.dt_imu_buffer.append((rospy.Time.now(), msg))
            
    def find_nearest_pair(self):
        with self.lock:
            if not self.dt_imu_buffer or not self.recons_buffer:
                return None, None

            latest_recons_time, latest_recons = self.recons_buffer[-1]
            min_diff = float('inf')
            best_imu = None
            for imu_time, imu in reversed(self.dt_imu_buffer):
                time_diff = abs((imu_time - latest_recons_time).to_sec())
                # print(f'time_diff:{time_diff}')

                if time_diff > self.max_delay:
                    continue
                    
                if time_diff < min_diff:
                    min_diff = time_diff
                    best_imu = imu

                elif time_diff > min_diff + self.time_tolerance:
                    break
            
            return best_imu, latest_recons if min_diff <= self.max_delay else (None, None)

    def start(self):
        self.online_enhanced_thread.start()
   
    def stop(self):
        self.stop_event.set()
        self.online_enhanced_thread.join()

class DTMav:
    def __init__(self, ID, IP, Port, Connect='sim', LocatSources='Dtcap') -> None:
        self.ID = ID 
        self.IP = IP
        self.Port = Port
        self.Connect = Connect
        self.LocatSources = LocatSources

        self.mav = PX4MavCtrler.PX4MavCtrler(self.ID, self.IP)

        if self.LocatSources != 'source':
            rospy.set_param('use_imu_source', False)

        self.caseID, self.caseInfo, self.ctrlSeq = self.get_cmd()
        print(f'mav{self.ID} case {self.caseID} ctrlSeq: ',self.ctrlSeq)

        # Init test case
        self.lastTime = time.time()
        self.MavCmdInd = 0
        self.MavCmdNum = len(self.ctrlSeq)

        self.CFID = RflyCtrl.CmdCtrl(self.mav,self.ID,self.Connect) 
        self.CID1OBJ = self.CFID.CID1
        self.CID2OBJ = self.CFID.CID2

        # Init flight index variable
        self.EXITFLAG = False
        self.hz = 250
        self.is_alive = False
        self.round_over = False
        
    def get_cmd(self):
        db = RflyDB(json_path)
        caseID = db.GET_CASEID()[self.ID - 1][0]
        caseInfo = db.GET_CASEINFO(caseID)
        ctrlSeq = caseInfo.get('ControlSequence')
        case = re.split(';',ctrlSeq)
        cmd = np.array([])
        for i in range(len(case)):
            cmd = np.append(cmd,case[i])
        
        return caseID, caseInfo, cmd

    def Init_connection(self):
        print("Start init DtSim Mavloop mode!")
        self.mav.InitMavLoop()
        time.sleep(2.5)

        self.mav.InitTrueDataLoop()
        time.sleep(0.5)

        if self.LocatSources == 'source':
            self.imu_rec_task_dt = threading.Thread(target=self.update_IMU_dtPub, args=())
            self.imu_rec_task_dt.start()
        else:
            self.imu_rec_task_dt = threading.Thread(target=self.update_IMUSub, args=())
            self.imu_rec_task_dt.start()


        time.sleep(5)
        self.mav.initOffboard()
        time.sleep(3)

    def End_connection(self):
        self.mav.endMavLoop() 
        time.sleep(1)
   
    def update_IMU_dtPub(self):
        acc_pub = rospy.Publisher('dt_acc', Float32MultiArray, queue_size=10)
        rate = rospy.Rate(250)  
        while not rospy.is_shutdown():
            if self.round_over:
                break

            acc_msg = Float32MultiArray()
            acc_msg.data = self.mav.uavAccB
            acc_pub.publish(acc_msg)

            rate.sleep()

    def update_IMUSub(self):
        dt_acc_msg = [0] * 16
        rate = rospy.Rate(250) 
        self.imu_queue = queue.Queue(maxsize=3000)
        DATA_LENGTH = DP.seq_len * DP.input_channel  
        self.lowpass_alpha = 1 
        self.filtered_vlue = None

        while True:
            if self.round_over:
                break           
            
            use_imu_source = rospy.get_param('use_imu_source')
            if use_imu_source:

                msg = rospy.wait_for_message('dt_acc', Float32MultiArray, timeout=None)    #enhanced_imu dt_acc
                dt_acc_msg[0] = 1
                dt_acc_msg[1] = -1
                dt_acc_msg[2] = -1
                dt_acc_msg[3] = msg.data[0]
                dt_acc_msg[4] = msg.data[1]
                dt_acc_msg[5] = msg.data[2]
                self.mav.SendHILCtrlMsg(mode=15, flag=1, ctrls=dt_acc_msg)
                print(f'Send!!!!')
                
            else:
                pass

            rate.sleep()

    def Trigger(self,ctrlseq):
        global mission
        cmdseq = ctrlseq # '2,3,0,0,-20'
        cmdseq = re.findall(r'-?\d+\.?[0-9]*',cmdseq) # ['2', '3', '0', '0', '-20']
        cmdCID = cmdseq[0]
        if  cmdCID in self.CFID.CID:
            FID = self.CFID.FIDPro(cmdCID)
            # if has param
            if len(cmdseq) > 2:
                cmd_id = cmdseq[1]
                params = [float(val) for val in cmdseq[2:]]
                FID[cmd_id](params)
                # if cmd_id != '9' or (cmd_id == '9' and self.Connect == 'real'):
                #     FID[cmd_id](params)
            else:
                '''mission mode'''
                if cmdseq[1] == '8':
                    FID[cmdseq[1]](mission)
                else:
                    FID[cmdseq[1]]()
        else:
            print(f'mav{self.ID} Command input error, please re-enter')

    def Run(self):
        self.Init_connection()

        self.is_alive = True
        while True:
            # 250HZ receiving data
            self.lastTime = self.lastTime + (1.0/self.hz)
            sleepTime = self.lastTime - time.time()
            if sleepTime > 0:
                time.sleep(sleepTime)
            else:
                self.lastTime = time.time()
    
            # Processing instruction sequence
            self.Trigger(self.ctrlSeq[self.MavCmdInd])
            # If one instruction sequence is completed, the next instruction is processed
            if re.findall(r'-?\d+\.?[0-9]*',self.ctrlSeq[self.MavCmdInd])[0] == '1' and self.CID1OBJ.isDone == 1 or re.findall(r'-?\d+\.?[0-9]*',self.ctrlSeq[self.MavCmdInd])[0] == '2' and self.CID2OBJ.isDone == 1:
                self.MavCmdInd = self.MavCmdInd + 1
            
            if self.MavCmdInd >= self.MavCmdNum and self.EXITFLAG == False:
                self.EXITFLAG = True
                print(f'mav{self.ID}: CaseID {self.caseID} test completed')
                break

        self.round_over = True
        self.End_connection()

if __name__ == "__main__":

    mission = MavConfig.generate_trajectory(shape='circle', total_time=20, time_step=0.1, repetitions=1.5, radius=2, center_z=-1)
    # MavConfig.plot_single_trajectory(mission,title='mission', save_path='mission.png')

    rospy.init_node('rflydt', anonymous=False)
    json_path = os.path.join(sys.path[0], "config", "db.json")

    '''[ID, IP, Port, is_Mocap]'''
    drones = [
        {
            "ID": 1,
            "IP": '127.0.0.1',
            "Port": '20100',
            "Connect": 'sim',
            "LocatSources": 'source'
        },
        {
            "ID": 2,
            "IP": '127.0.0.1',
            "Port": '20102',
            "Connect": 'v2v',
            "LocatSources": 'None'
        }
    ]

    REG.sycn_cmd_barrier = threading.Barrier(len(drones))

    mavs = []
    threads = []
    for drone in drones:
        ID, IP, Port, Connect, LocatSource = drone['ID'], drone['IP'], drone['Port'], drone['Connect'], drone['LocatSources']
        mav = DTMav(ID, IP, Port, Connect, LocatSource)
        thread = threading.Thread(target=mav.Run)
        mavs.append(mav)
        threads.append(thread)
    
    for thread in threads:
        thread.start()

    from utils.MyAgent import *
    device = 'cpu'
    model_name = 'MyAgent.pth'
    folder_name = model_name.split('.')[0]
    path = os.path.join(sys.path[0], '..', 'model', 'model', 'train', folder_name, model_name)
    model = torch.load(path, weights_only=False, map_location=torch.device('cpu'))
    model.to(device)
    EnDT = EnhancedDT(model)
    EnDT.start()
    
    hz = 250
    lastTime = time.time()
    while True:
        lastTime = lastTime + (1.0/hz)
        sleepTime = lastTime - time.time()
        if sleepTime > 0:
            time.sleep(sleepTime)
        else:
            lastTime = time.time()

        if all(mav.round_over for mav in mavs):
            # EnDT.stop()
            # sw.End()
            break
