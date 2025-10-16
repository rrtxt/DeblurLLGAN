import numpy as np
import os
import ntpath
import time
import json
import csv
from datetime import datetime
from . import util
from . import html

class Visualizer():
    def __init__(self, opt):
        # self.opt = opt
        self.display_id = opt.display_id
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        
        # Enhanced logging options
        self.log_dir = getattr(opt, 'log_dir', None)  # Custom log directory
        self.save_csv = getattr(opt, 'save_csv', True)  # Save CSV format
        self.save_json = getattr(opt, 'save_json', False)  # Save JSON format
        self.backup_logs = getattr(opt, 'backup_logs', True)  # Create backup copies
        
        if self.display_id > 0:
            import visdom
            self.vis = visdom.Visdom(server=opt.display_server, port = opt.display_port)
            self.display_single_pane_ncols = opt.display_single_pane_ncols

        if self.use_html:
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        
        # Enhanced log file setup
        if self.log_dir:
            # Use custom log directory
            log_base_dir = self.log_dir
        else:
            # Use default checkpoints directory
            log_base_dir = opt.checkpoints_dir
        
        self.log_dir_path = os.path.join(log_base_dir, opt.name, 'logs')
        util.mkdirs([self.log_dir_path])
        
        # Initialize log files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_name = os.path.join(self.log_dir_path, 'loss_log.txt')
        self.csv_log_name = os.path.join(self.log_dir_path, f'loss_log_{timestamp}.csv')
        self.json_log_name = os.path.join(self.log_dir_path, f'loss_log_{timestamp}.json')
        
        # Initialize log data structures
        self.log_data = {
            'timestamp': [],
            'epoch': [],
            'iteration': [],
            'time_per_iter': [],
            'losses': {}
        }
        
        # Create backup of existing log if it exists
        if self.backup_logs and os.path.exists(self.log_name):
            backup_name = os.path.join(self.log_dir_path, f'loss_log_backup_{timestamp}.txt')
            import shutil
            shutil.copy2(self.log_name, backup_name)
            print(f'Backup of existing log created: {backup_name}')
        
        # Initialize text log
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)
        
        # Initialize CSV log if enabled
        if self.save_csv:
            self.csv_initialized = False
        
        # Initialize JSON log if enabled
        if self.save_json:
            with open(self.json_log_name, 'w') as json_file:
                json.dump({'training_log': [], 'metadata': {'experiment_name': opt.name, 'start_time': now}}, json_file, indent=2)

    # |visuals|: dictionary of images to display or save
    def display_current_results(self, visuals, epoch):
        if self.display_id > 0: # show images in the browser
            if self.display_single_pane_ncols > 0:
                h, w = next(iter(visuals.values())).shape[:2]
                table_css = """<style>
    table {border-collapse: separate; border-spacing:4px; white-space:nowrap; text-align:center}
    table td {width: %dpx; height: %dpx; padding: 4px; outline: 4px solid black}
</style>""" % (w, h)
                ncols = self.display_single_pane_ncols
                title = self.name
                label_html = ''
                label_html_row = ''
                nrows = int(np.ceil(len(visuals.items()) / ncols))
                images = []
                idx = 0
                for label, image_numpy in visuals.items():
                    label_html_row += '<td>%s</td>' % label
                    images.append(image_numpy.transpose([2, 0, 1]))
                    idx += 1
                    if idx % ncols == 0:
                        label_html += '<tr>%s</tr>' % label_html_row
                        label_html_row = ''
                white_image = np.ones_like(image_numpy.transpose([2, 0, 1]))*255
                while idx % ncols != 0:
                    images.append(white_image)
                    label_html_row += '<td></td>'
                    idx += 1
                if label_html_row != '':
                    label_html += '<tr>%s</tr>' % label_html_row
                # pane col = image row
                self.vis.images(images, nrow=ncols, win=self.display_id + 1,
                                padding=2, opts=dict(title=title + ' images'))
                label_html = '<table>%s</table>' % label_html
                self.vis.text(table_css + label_html, win = self.display_id + 2,
                              opts=dict(title=title + ' labels'))
            else:
                idx = 1
                for label, image_numpy in visuals.items():
                    #image_numpy = np.flipud(image_numpy)
                    self.vis.image(image_numpy.transpose([2,0,1]), opts=dict(title=label),
                                       win=self.display_id + idx)
                    idx += 1

        if self.use_html: # save images to a html file
            for label, image_numpy in visuals.items():
                img_path = os.path.join(self.img_dir, 'epoch%.3d_%s.png' % (epoch, label))
                util.save_image(image_numpy, img_path)
            # update website
            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, reflesh=1)
            for n in range(epoch, 0, -1):
                webpage.add_header('Results of Epoch [%d]' % n)
                ims = []
                txts = []
                links = []

                for label, image_numpy in visuals.items():
                    img_path = 'epoch%.3d_%s.png' % (n, label)
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    # errors: dictionary of error labels and values
    def plot_current_errors(self, epoch, counter_ratio, opt, errors):
        if not hasattr(self, 'plot_data'):
            self.plot_data = {'X':[],'Y':[], 'legend':list(errors.keys())}
        self.plot_data['X'].append(epoch + counter_ratio)
        self.plot_data['Y'].append([errors[k] for k in self.plot_data['legend']])
        self.vis.line(
            X=np.stack([np.array(self.plot_data['X'])]*len(self.plot_data['legend']),1),
            Y=np.array(self.plot_data['Y']),
            opts={
                'title': self.name + ' loss over time',
                'legend': self.plot_data['legend'],
                'xlabel': 'epoch',
                'ylabel': 'loss'},
            win=self.display_id)

    # errors: same format as |errors| of plotCurrentErrors
    def print_current_errors(self, epoch, i, errors, t):
        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, i, t)
        for k, v in errors.items():
            message += '%s: %.3f ' % (k, v)

        print(message)
        
        # Save to text log
        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)
        
        # Save to CSV log
        if self.save_csv:
            self._save_to_csv(epoch, i, errors, t)
        
        # Save to JSON log
        if self.save_json:
            self._save_to_json(epoch, i, errors, t)
    
    def _save_to_csv(self, epoch, i, errors, t):
        """Save loss data to CSV format"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Prepare row data
        row_data = {
            'timestamp': current_time,
            'epoch': epoch,
            'iteration': i,
            'time_per_iter': t
        }
        row_data.update(errors)
        
        # Write to CSV
        with open(self.csv_log_name, 'a', newline='') as csvfile:
            fieldnames = ['timestamp', 'epoch', 'iteration', 'time_per_iter'] + list(errors.keys())
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # Write header if first time
            if not self.csv_initialized:
                writer.writeheader()
                self.csv_initialized = True
            
            writer.writerow(row_data)
    
    def _save_to_json(self, epoch, i, errors, t):
        """Save loss data to JSON format"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        log_entry = {
            'timestamp': current_time,
            'epoch': epoch,
            'iteration': i,
            'time_per_iter': t,
            'losses': errors
        }
        
        # Read existing data
        with open(self.json_log_name, 'r') as json_file:
            data = json.load(json_file)
        
        # Append new entry
        data['training_log'].append(log_entry)
        
        # Write back to file
        with open(self.json_log_name, 'w') as json_file:
            json.dump(data, json_file, indent=2)
    
    def save_log_summary(self):
        """Save a summary of the training logs"""
        if hasattr(self, 'plot_data') and self.plot_data:
            summary = {
                'experiment_name': self.name,
                'total_epochs': max(self.plot_data['X']) if self.plot_data['X'] else 0,
                'total_iterations': len(self.plot_data['X']),
                'loss_names': self.plot_data['legend'],
                'final_losses': self.plot_data['Y'][-1] if self.plot_data['Y'] else [],
                'min_losses': [min([row[i] for row in self.plot_data['Y']]) for i in range(len(self.plot_data['legend']))] if self.plot_data['Y'] else [],
                'max_losses': [max([row[i] for row in self.plot_data['Y']]) for i in range(len(self.plot_data['legend']))] if self.plot_data['Y'] else []
            }
            
            summary_file = os.path.join(self.log_dir_path, 'training_summary.json')
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            
            print(f'Training summary saved to: {summary_file}')

    # save image to the disk
    def save_images(self, webpage, visuals, image_path):
        image_dir = webpage.get_image_dir()
        short_path = ntpath.basename(image_path[0])
        name = os.path.splitext(short_path)[0]

        webpage.add_header(name)
        ims = []
        txts = []
        links = []

        for label, image_numpy in visuals.items():
            image_name = '%s_%s.png' % (name, label)
            save_path = os.path.join(image_dir, image_name)
            util.save_image(image_numpy, save_path)

            ims.append(image_name)
            txts.append(label)
            links.append(image_name)
        webpage.add_images(ims, txts, links, width=self.win_size)
