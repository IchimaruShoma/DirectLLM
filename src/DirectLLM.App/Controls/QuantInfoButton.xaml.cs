using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Input;

namespace DirectLLM.App.Controls;

/// <summary>The info button beside a quantization tag: its <see cref="QuantInfoCard"/> on hover, and on click, touch or
/// Enter in a flyout.</summary>
public sealed partial class QuantInfoButton : UserControl
{
    public static readonly DependencyProperty InfoProperty =
        DependencyProperty.Register(nameof(Info), typeof(QuantInfoViewModel), typeof(QuantInfoButton), new PropertyMetadata(null));

    private readonly DispatcherTimer _hover = new() { Interval = TimeSpan.FromMilliseconds(500) };

    public QuantInfoButton()
    {
        InitializeComponent();
        // The click of a user who already sees the card reaches the button and pins it.
        HoverFlyout.OverlayInputPassThroughElement = InfoButton;
        _hover.Tick += (_, _) => ShowOnHover();
        Unloaded += (_, _) => _hover.Stop();
    }

    private void Button_PointerEntered(object sender, PointerRoutedEventArgs e)
    {
        if (e.Pointer.PointerDeviceType == Microsoft.UI.Input.PointerDeviceType.Mouse)
        {
            _hover.Start();
        }
    }

    private void Button_PointerExited(object sender, PointerRoutedEventArgs e) => _hover.Stop();

    private void Button_Click(object sender, RoutedEventArgs e)
    {
        _hover.Stop();
        HoverFlyout.Hide();
    }

    /// <summary>Shows the card without taking the focus; it closes when the pointer moves away.</summary>
    private void ShowOnHover()
    {
        _hover.Stop();
        if (InfoButton.Flyout is { IsOpen: false })
        {
            HoverFlyout.ShowAt(InfoButton, new FlyoutShowOptions { ShowMode = FlyoutShowMode.TransientWithDismissOnPointerMoveAway });
        }
    }

    public QuantInfoViewModel? Info
    {
        get => (QuantInfoViewModel?)GetValue(InfoProperty);
        set => SetValue(InfoProperty, value);
    }
}
