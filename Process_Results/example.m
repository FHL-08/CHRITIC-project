% Example plot
x = linspace(0,10,1000);
y = sin(5*x)./(1+x);
figure;
ax1 = axes;
plot(ax1, x, y, 'LineWidth', 1.5);
title(ax1, 'Main Plot');

% Create second axes for zoomed view
ax2 = axes('Position',[0.65 0.65 0.25 0.25]); % top-right inset
box(ax2,'on');
title(ax2,'Zoomed View');

% Draw draggable circle ROI
h = drawcircle(ax1,'Center',[5 0],'Radius',0.5);

% Update zoomed view whenever the circle moves
addlistener(h,'MovingROI',@(src,evt) updateZoom(ax1,ax2,h));
addlistener(h,'ROIMoved', @(src,evt) updateZoom(ax1,ax2,h));

% Initial update
updateZoom(ax1,ax2,h);

function updateZoom(ax1,ax2,h)
    % Get circle bounds
    c = h.Center;
    r = h.Radius;

    % Define zoom window
    xlim(ax2, [c(1)-r, c(1)+r]);
    ylim(ax2, [c(2)-r, c(2)+r]);

    % Copy the plotted objects into the zoom axes
    cla(ax2);
    ax1Children = ax1.Children;
    copyobj(ax1Children, ax2);
end
